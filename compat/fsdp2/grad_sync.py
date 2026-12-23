"""FSDP2 gradient synchronization and optimizer gradient publication."""

import numpy as np

from jittor.distributed.fsdp.gradients import (
    _sync_sharded_grads_from_full_grads as _native_sync_sharded_grads)

import jittor as jt

from . import common, shard
from ..diagnostics import EXPECTED, swallowed


_EXPORTS = (
    "sync_sharded_grads",
    "_sync_sharded_grads_from_full_grads",
    "_globally_used_grads",
    "_visible_full_grads_from_shards",
    "_local_grad_from_visible_full",
    "_sync_visible_full_grads_to_optimizer",
    "refresh_visible_full_grads",
    "_fsdp_states_from_optimizers",
    "optimizer_has_fsdp_params",
    "optimizer_has_non_fsdp_params",
    "collect_fsdp_full_params_for_backward",
    "fill_fsdp_optimizer_grads_from_grad_map",
)


def sync_sharded_grads(module, loss=None, *, divide_by_world_size=True):
    """Return rank-local sharded gradients for a true-FSDP-managed module.

    The helper computes gradients against gathered full parameters, then
    reduce-scatters each flattened gradient so optimizers can update local shards.
    It is intentionally explicit: Jittor's generic optimizer integration does not
    yet know about FSDP2 sharded parameters.
    """
    state = getattr(module, "_fsdp_state", None)
    if state is None or not getattr(state, "true_fsdp_initialized", False):
        params = list(module.parameters())
        return jt.grad(loss, params) if loss is not None else []
    if loss is None:
        raise ValueError("sync_sharded_grads() requires a loss for true FSDP2")
    has_forward_params = all(getattr(entry, "full_param", None) is not None
                             for entry in state.true_fsdp_params
                             if getattr(entry, "requires_grad", True))
    if not getattr(state, "true_fsdp_unsharded", False) and not has_forward_params:
        shard._unshard_module_params(module)
    full_params = [entry.full_param for entry in state.true_fsdp_params
                   if getattr(entry, "requires_grad", True)]
    if not full_params:
        return [None] * len(state.true_fsdp_params)
    full_grads = jt.grad(loss, full_params)
    grads = iter(full_grads)
    full_grads = [next(grads) if getattr(entry, "requires_grad", True) else None
                  for entry in state.true_fsdp_params]
    sharded = _sync_sharded_grads_from_full_grads(
        state, full_grads, divide_by_world_size=divide_by_world_size)
    # The gathered parameters have served their purpose; holding them is what
    # made a sharded model cost more memory than an unsharded one.
    shard._release_full_params(state)
    return sharded


@common._state_frontend
def _sync_sharded_grads_from_full_grads(state, full_grads, *, divide_by_world_size=True):
    return _native_sync_sharded_grads(
        state, full_grads, divide_by_world_size=divide_by_world_size, api=shard)


def _state_has_peers(state):
    if state is None:
        return common._world_size() > 1
    shard_size = int(getattr(state, "true_fsdp_world_size", 1))
    replicate = getattr(state, "replicate_group", None)
    replicate_size = replicate.size() if replicate is not None else 1
    return shard_size > 1 or replicate_size > 1


def _globally_used_grads(local_used, state=None):
    if not _state_has_peers(state):
        return list(local_used)
    flags = jt.array(np.asarray(local_used, dtype=np.int32))
    reduced = flags
    shard_group = getattr(state, "shard_group", None)
    if state is None or int(getattr(state, "true_fsdp_world_size", 1)) > 1:
        if shard_group is None:
            if not callable(getattr(reduced, "mpi_all_reduce", None)):
                raise RuntimeError("FSDP2 unused-gradient synchronization requires all_reduce")
            reduced = reduced.mpi_all_reduce("sum")
        elif shard_group.size() > 1:
            if (shard_group._get_backend_name() in ("nccl", "hccl")
                    and getattr(reduced, "placement_backend", None) == 0):
                reduced = reduced.cuda(jt.current_device())
            reduced = shard_group._all_reduce(reduced, "sum")
    replicate = getattr(state, "replicate_group", None)
    if replicate is not None and replicate.size() > 1:
        if (replicate._get_backend_name() in ("nccl", "hccl")
                and getattr(reduced, "placement_backend", None) == 0):
            reduced = reduced.cuda(jt.current_device())
        reduced = replicate._all_reduce(reduced, "sum")
    return [bool(value) for value in np.asarray(reduced.numpy()).reshape(-1)]


def _visible_full_grads_from_shards(state):
    visible = []
    for entry in state.true_fsdp_params:
        full = getattr(entry, "full_param", None)
        visible.append(
            full is not None
            and getattr(entry.owner, entry.attr, None) is full
            and isinstance(getattr(entry.shard, "_torch_grad", None), jt.Var))
    if not any(visible):
        return [None] * len(visible)
    if getattr(state, "true_fsdp_flat", False):
        parts = []
        real_numel = 0
        for entry, used in zip(state.true_fsdp_params, visible):
            grad = getattr(entry.shard, "_torch_grad", None)
            part = grad if used else jt.zeros_like(entry.shard)
            part_numel = common._param_numel(part)
            if part_numel:
                parts.append(common._flatten_var(part))
                real_numel += part_numel
        if real_numel < int(state.true_fsdp_flat_shard_numel):
            parts.append(common._zeros_like_shape(
                state.true_fsdp_flat_shard,
                (int(state.true_fsdp_flat_shard_numel) - real_numel,),
                dtype=state.true_fsdp_flat_shard.dtype))
        local_flat = parts[0] if len(parts) == 1 else jt.concat(parts, dim=0)
        full_flat = local_flat if state.true_fsdp_world_size <= 1 else common._all_gather_shards(local_flat, getattr(state, "shard_group", None))
        return [
            common._slice_flat(full_flat, entry.flat_offset, entry.numel).reshape(entry.shape)
            if used else None
            for entry, used in zip(state.true_fsdp_params, visible)
        ]
    out = []
    for entry, used in zip(state.true_fsdp_params, visible):
        if not used:
            out.append(None)
            continue
        local = getattr(entry.shard, "_torch_grad")
        gathered = local if state.true_fsdp_world_size <= 1 else common._all_gather_shards(local, getattr(state, "shard_group", None))
        gathered = common._slice_flat(common._flatten_var(gathered), 0, entry.numel)
        out.append(gathered.reshape(entry.shape))
    return out


def _local_grad_from_visible_full(state, entry, full_grad):
    flat = common._flatten_var(full_grad)
    if getattr(state, "true_fsdp_flat", False):
        rank_start = int(state.true_fsdp_rank) * int(state.true_fsdp_flat_shard_numel)
        param_start = int(entry.flat_offset)
        param_end = param_start + int(entry.numel)
        overlap_start = max(rank_start, param_start)
        overlap_end = min(
            rank_start + int(state.true_fsdp_flat_shard_numel), param_end)
        start_in_param = max(overlap_start - param_start, 0)
        return jt.Var.copy(common._slice_flat(
            flat, start_in_param, max(overlap_end - overlap_start, 0)))
    padded = common._pad_flat(flat, entry.padded_numel)
    return jt.Var.copy(common._slice_flat(
        padded, int(state.true_fsdp_rank) * int(entry.shard_numel),
        int(entry.shard_numel)))


def _sync_visible_full_grads_to_optimizer(opt):
    for pg in getattr(opt, "param_groups", []):
        params = list(pg.get("params", []))
        grads = pg.get("grads")
        for i, param in enumerate(params):
            state, entry = shard._fsdp_param_entry(param)
            if state is None:
                continue
            full = getattr(entry, "full_param", None)
            if full is None or getattr(entry.owner, entry.attr, None) is not full:
                continue
            full_grad = getattr(full, "_torch_grad", None)
            if not isinstance(full_grad, jt.Var):
                continue
            if grads is None:
                grads = pg["grads"] = [None] * len(params)
            while len(grads) < len(params):
                grads.append(None)
            local = _local_grad_from_visible_full(
                state, entry, full_grad).stop_grad()
            existing = grads[i]
            if isinstance(existing, jt.Var) and list(existing.shape) == list(local.shape):
                existing.update(local)
                local = existing
            object.__setattr__(local, "_fsdp_norm_group", getattr(state, "shard_group", None))
            grads[i] = local
            entry.last_grad = local
            object.__setattr__(entry.shard, "_torch_grad", local)
            object.__setattr__(param, "_torch_grad", local)
            object.__setattr__(opt, "_Optimizer__zero_grad", False)
            try:
                opt._build_grad_map()
            except EXPECTED as exc:
                swallowed("fsdp2/grad_sync.py _sync_visible_full_grads_to_optimizer: opt._build_grad_map()", exc,
                          "the optimizer keeps the grad map from before this sync, so "
                          "step() may apply stale or missing gradients")


def _clear_pending_full_grads_for_optimizer(state, opt):
    pending = getattr(state, "true_fsdp_pending_full_grads", None)
    if pending is None:
        return
    owned = {
        id(entry) for pg in getattr(opt, "param_groups", ())
        for param in pg.get("params", ())
        for owner, entry in (shard._fsdp_param_entry(param),)
        if owner is state and entry is not None
    }
    if not owned:
        return
    pending = [None if id(entry) in owned else grad
               for entry, grad in zip(state.true_fsdp_params, pending)]
    state.true_fsdp_pending_full_grads = pending if any(
        grad is not None for grad in pending) else None


def refresh_visible_full_grads(opt):
    for state in _fsdp_states_from_optimizers([opt]):
        if getattr(opt, "_Optimizer__zero_grad", False):
            _clear_pending_full_grads_for_optimizer(state, opt)
            # A gradient may also be held by the DTensor lookup cache.
            # Only discard entries actually cleared by this optimizer.
            cached = getattr(state, "true_fsdp_last_grads", None)
            for index, entry in enumerate(state.true_fsdp_params):
                if getattr(entry.shard, "_torch_grad", None) is None:
                    entry.last_grad = None
                    if cached is not None:
                        cached[index] = None
            if cached is not None and all(grad is None for grad in cached):
                state.true_fsdp_last_flat_grad = None
        for entry, full_grad in zip(
                state.true_fsdp_params,
                _visible_full_grads_from_shards(state)):
            full = getattr(entry, "full_param", None)
            if full is not None and isinstance(full_grad, jt.Var):
                full_grad = full_grad.stop_grad()
                existing = getattr(entry, "full_public_grad", None)
                if not isinstance(existing, jt.Var):
                    existing = getattr(full, "_torch_grad", None)
                if isinstance(existing, jt.Var) \
                        and list(existing.shape) == list(full_grad.shape):
                    existing.update(full_grad)
                    full_grad = existing.stop_grad()
                # A visible full gradient is already replicated, even though
                # its parameter is FSDP-managed. Do not reduce its norm again.
                object.__setattr__(full_grad, "_fsdp_norm_group", None)
                object.__setattr__(full, "_torch_grad", full_grad)
                entry.full_public_grad = full_grad


def _fsdp_states_from_optimizers(optimizers):
    states = []
    seen = set()
    for opt in optimizers or ():
        for pg in getattr(opt, "param_groups", []):
            for param in pg.get("params", []):
                state, _ = shard._fsdp_param_entry(param)
                if state is None:
                    continue
                sid = id(state)
                if sid in seen:
                    continue
                seen.add(sid)
                states.append(state)
    return states


def optimizer_has_fsdp_params(opt):
    return bool(_fsdp_states_from_optimizers([opt]))


def optimizer_has_non_fsdp_params(opt):
    for pg in getattr(opt, "param_groups", []):
        for param in pg.get("params", []):
            if not shard.is_fsdp_managed_param(param):
                return True
    return False


class _OffloadReplay:
    """Return gathered weights and their completed gradients to host after replay."""

    def __init__(self, accumulate):
        self.accumulate = accumulate

    def __call__(self, values, leaves, gradients):
        self.accumulate(values, leaves, gradients)
        for value, grad in zip(values, gradients):
            if getattr(value, "_jittor_fsdp2_role", None) != "full":
                continue
            state = value._jittor_fsdp2_state
            if state.reshard_after_forward:
                import os as _os
                if (bool(getattr(jt.flags, "use_acl", 0))
                        and not getattr(state, "offload_params", False)
                        and _os.environ.get("JT_FSDP2_ACL_CPU_STAGE", "0") != "1"):
                    continue
                if grad is not None:
                    grad.migrate_to_cpu()
                value.migrate_to_cpu()


def collect_fsdp_full_params_for_backward(optimizers):
    from jittor.autograd.checkpoint import _replay_accumulator
    states = _fsdp_states_from_optimizers(optimizers)
    accumulate = _replay_accumulator.get()
    if (accumulate is not None and not isinstance(accumulate, _OffloadReplay)
            and any(getattr(state, "reshard_after_forward", False) for state in states)):
        # The Torch backward scope owns the token and resets it on exit.
        _replay_accumulator.set(_OffloadReplay(accumulate))
    targets = []
    seen = set()
    for state in states:
        if getattr(state, "checkpoint_backward", False):
            targets.extend(e.shard for e in state.true_fsdp_params if e.requires_grad)
            if not any(getattr(e, "pending_full_params", None) for e in state.true_fsdp_params):
                continue
        has_forward_params = all(
            (getattr(entry, "full_param", None) is not None
             or bool(getattr(entry, "pending_full_params", None)))
            for entry in state.true_fsdp_params
            if getattr(entry, "requires_grad", True)
        )
        if not has_forward_params:
            module = getattr(state, "true_fsdp_module", None)
            if module is not None:
                shard._unshard_module_params(module)
        for entry in state.true_fsdp_params:
            if not getattr(entry, "requires_grad", True):
                continue
            pending = getattr(entry, "pending_full_params", None)
            candidates = list(pending) if pending else []
            full = getattr(entry, "full_param", None)
            if full is not None and all(item is not full for item in candidates):
                candidates.append(full)
            for item in candidates:
                item_id = id(item)
                if item_id not in seen:
                    seen.add(item_id)
                    targets.append(item)
    return targets


def fill_fsdp_optimizer_grads_from_grad_map(optimizers, grad_by_id, *,
                                            divide_by_world_size=True):
    states = _fsdp_states_from_optimizers(optimizers)
    if not states:
        return False
    entry_grad = {}
    # A second microbatch can reuse a published gradient immediately. Only
    # consume slots that this optimizer actually owns and is accumulating.
    accumulated_shards = set()
    accumulating = {}
    for opt in optimizers or ():
        if not getattr(opt, "_Optimizer__zero_grad", True):
            for group in opt.param_groups:
                for param, grad in zip(group["params"], group.get("grads") or ()):
                    if isinstance(grad, jt.Var):
                        accumulating[id(param)] = grad
    # Pre-compute boolean-only local_used flags across peer-synced states sharing
    # the same collective groups so we execute ONE all_reduce + ONE .numpy()
    # instead of 1 per FSDP unit (saves 36 blocking syncs with ZERO extra HBM).
    batched_globally_used = {}
    group_buckets = {}
    for state in states:
        if not getattr(state, "requires_gradient_sync", True) or not _state_has_peers(state):
            continue
        staged_peek = getattr(state, "checkpoint_backward", False)
        pending_peek = getattr(state, "true_fsdp_pending_full_grads", None)
        if pending_peek is not None:
            for opt in optimizers or ():
                if getattr(opt, "_Optimizer__zero_grad", True):
                    _clear_pending_full_grads_for_optimizer(state, opt)
            pending_peek = getattr(state, "true_fsdp_pending_full_grads", None)
        local_flags = []
        for idx_e, entry in enumerate(state.true_fsdp_params):
            if not getattr(entry, "requires_grad", True):
                local_flags.append(False)
                continue
            full = getattr(entry, "full_param", None)
            pending_fulls = getattr(entry, "pending_full_params", None)
            full_ids = []
            if pending_fulls:
                full_ids = [id(item) for item in pending_fulls if item is not None]
            if full is not None and id(full) not in full_ids:
                full_ids.append(id(full))
            if not full_ids:
                saved_ids = getattr(entry, "_jittor_fsdp_full_param_ids", None)
                if saved_ids:
                    full_ids = list(saved_ids)
                else:
                    saved_one = getattr(entry, "_jittor_fsdp_full_param_id", None)
                    full_ids = [saved_one] if saved_one is not None else []
            has_local = bool(staged_peek and vars(entry).get("backward_contribution") is not None)
            if not has_local:
                has_local = any(grad_by_id.get(fid) is not None for fid in full_ids)
            if not has_local and pending_peek is not None:
                has_local = pending_peek[idx_e] is not None
            local_flags.append(has_local)
        shard_grp = getattr(state, "shard_group", None)
        rep_grp = getattr(state, "replicate_group", None)
        gkey = (
            int(getattr(state, "true_fsdp_world_size", 1)) > 1,
            id(shard_grp),
            id(rep_grp),
        )
        group_buckets.setdefault(gkey, []).append((state, local_flags))
    for _, items in group_buckets.items():
        if len(items) == 1:
            st0, fl0 = items[0]
            batched_globally_used[id(st0)] = _globally_used_grads(fl0, st0)
        else:
            flat_flags = []
            for _, fl in items:
                flat_flags.extend(fl)
            reduced_all = _globally_used_grads(flat_flags, items[0][0])
            pos = 0
            for st, fl in items:
                n_fl = len(fl)
                batched_globally_used[id(st)] = reduced_all[pos:pos + n_fl]
                pos += n_fl

    for state in states:
        staged = getattr(state, "checkpoint_backward", False)
        state.checkpoint_backward = False
        pending = getattr(state, "true_fsdp_pending_full_grads", None)
        if pending is not None:
            for opt in optimizers or ():
                if getattr(opt, "_Optimizer__zero_grad", True):
                    _clear_pending_full_grads_for_optimizer(state, opt)
            pending = getattr(state, "true_fsdp_pending_full_grads", None)
        # ``_release_full_params`` drops the gathered Var after the first
        # reduce-scatter.  Keep only its identity-to-entry association so a
        # repeated call with the same grad map can still recognize a shared
        # parameter without retaining the full-size parameter itself.
        full_grads = []
        local_used = []
        for entry in state.true_fsdp_params:
            if not getattr(entry, "requires_grad", True):
                local_used.append(False)
                # Keep the full-gradient list aligned with the parameter
                # entries. The zero is only a collective placeholder;
                # ``local_used`` still prevents an optimizer update/state slot.
                full_grads.append(common._zeros_like_shape(
                    entry.shard, entry.shape, dtype=entry.dtype))
                continue
            pending_fulls = list(getattr(entry, "pending_full_params", None) or ())
            full = getattr(entry, "full_param", None)
            if full is not None and all(item is not full for item in pending_fulls):
                pending_fulls.append(full)
            if pending_fulls:
                full_ids = []
                seen_ids = set()
                for item in pending_fulls:
                    item_id = id(item)
                    if item_id not in seen_ids:
                        seen_ids.add(item_id)
                        full_ids.append(item_id)
                object.__setattr__(entry, "_jittor_fsdp_full_param_ids", tuple(full_ids))
                object.__setattr__(entry, "_jittor_fsdp_full_param_id", full_ids[-1])
            else:
                saved_ids = getattr(entry, "_jittor_fsdp_full_param_ids", None)
                if saved_ids:
                    full_ids = list(saved_ids)
                else:
                    saved_one = getattr(entry, "_jittor_fsdp_full_param_id", None)
                    full_ids = [saved_one] if saved_one is not None else []
            grad = vars(entry).pop("backward_contribution", None) if staged else None
            for full_id in full_ids:
                part = grad_by_id.get(full_id)
                if part is not None:
                    grad = part if grad is None else (grad + part)
            pending_grad = (pending[len(full_grads)] if pending is not None
                            else None)
            local_used.append(grad is not None or pending_grad is not None)
            if grad is None and pending_grad is None and getattr(state, "requires_gradient_sync", True):
                reference = full if full is not None else entry.shard
                grad = common._zeros_like_shape(
                    reference, entry.shape, dtype=entry.dtype)
            full_grads.append(grad)
        if not getattr(state, "requires_gradient_sync", True):
            _sync_sharded_grads_from_full_grads(
                state, full_grads, divide_by_world_size=divide_by_world_size)
            shard._release_full_params(state)
            continue
        if not any(local_used) and not _state_has_peers(state):
            # This backward pass never reached the state's parameters -- a second
            # optimizer's loss, say, while a sharded model sits idle in the same
            # process. On one rank there is no peer waiting on a collective, so
            # skip it rather than reduce zeros over the shards and overwrite the
            # gradients a previous pass left in the state.
            continue
        globally_used = batched_globally_used.get(id(state)) or _globally_used_grads(local_used, state)
        sharded = _sync_sharded_grads_from_full_grads(
            state, full_grads, divide_by_world_size=divide_by_world_size)
        if staged and not state.true_fsdp_flat:
            for i, (entry, used) in enumerate(zip(state.true_fsdp_params, globally_used)):
                existing = accumulating.get(id(entry.shard))
                if used and existing is not None and tuple(existing.shape) == tuple(sharded[i].shape):
                    existing.update((sharded[i] + existing).stop_grad())
                    sharded[i] = existing
                    accumulated_shards.add(id(entry.shard))
        if staged:
            # Finish this unit before staging the next full gradients from
            # the host. Only the reduced shards should survive this loop.
            jt.sync([g for g in sharded if g is not None], False, False)
        for entry, grad, used in zip(state.true_fsdp_params, sharded, globally_used):
            entry.last_grad = grad if used else None
            if used:
                entry_grad[(id(state), id(entry))] = grad
        # Same here: once this state's gradients are reduce-scattered onto the
        # shards, the full parameters and the full-size gradients hung off them
        # are dead weight until the next forward gathers them again. See
        # shard._release_full_params for the three buffers this frees.
        shard._release_full_params(state)

    filled_entries = set()
    for opt in optimizers or ():
        zero = getattr(opt, "_Optimizer__zero_grad", True)
        for pg in getattr(opt, "param_groups", []):
            grads_list = pg.get("grads")
            if grads_list is None:
                grads_list = pg["grads"] = [None] * len(pg.get("params", []))
            while len(grads_list) < len(pg.get("params", [])):
                grads_list.append(None)
            for i, param in enumerate(pg.get("params", [])):
                state, entry = shard._fsdp_param_entry(param)
                if state is None:
                    continue
                entry_key = (id(state), id(entry))
                if entry_key in filled_entries:
                    stored = getattr(entry.shard, "_torch_grad", None)
                    grads_list[i] = stored
                    object.__setattr__(param, "_torch_grad", stored)
                    continue
                grad = entry_grad.get((id(state), id(entry)))
                if grad is None:
                    continue
                existing = grads_list[i]
                if not isinstance(existing, jt.Var):
                    existing = getattr(param, "_torch_grad", None)
                # Identity alone does not imply accumulation. Two backward
                # calls may return the same gradient object (e.g. a constant).
                if existing is grad and id(entry.shard) in accumulated_shards:
                    stored = existing
                elif isinstance(existing, jt.Var) \
                        and list(existing.shape) == list(grad.shape):
                    if not zero:
                        grad = grad + existing
                    existing.update(grad)
                    stored = existing.stop_grad()
                else:
                    stored = grad.stop_grad()
                object.__setattr__(stored, "_fsdp_norm_group", getattr(state, "shard_group", None))
                grads_list[i] = stored
                object.__setattr__(param, "_torch_grad", stored)
                object.__setattr__(entry.shard, "_torch_grad", stored)
                filled_entries.add(entry_key)
        object.__setattr__(opt, "_Optimizer__zero_grad", False)
        try:
            opt._build_grad_map()
        except EXPECTED as exc:
            swallowed("fsdp2/grad_sync.py fill_fsdp_optimizer_grads_from_grad_map: opt._build_grad_map()", exc)
    for opt in optimizers or ():
        refresh_visible_full_grads(opt)
    return True


def _foreach_norm(self, ord=2, dtype=None):
    """Combine per-rank powers before returning an offloaded DTensor norm."""
    from ..torch.foreach import _foreach_norm as local_norm
    norms = list(local_norm(self, ord, dtype))
    groups = {}
    for index, grad in enumerate(self):
        group = getattr(grad, "_fsdp_norm_group", None)
        if group is not None and group.size() > 1:
            groups.setdefault(group, []).append(index)
    p = float(ord)
    for group, indices in groups.items():
        values = jt.concat([norms[i].reshape((1,)) for i in indices])
        if group._get_backend_name() in ("nccl", "hccl"):
            values = values.cuda(jt.current_device())
        if abs(p) == float("inf"):
            values = group._all_reduce(values, "max" if p > 0 else "min")
        elif p == 0:
            values = group._all_reduce(values, "sum")
        else:
            values = group._all_reduce(values ** p, "sum") ** (1 / p)
        values = values.to(norms[indices[0]].device)
        for offset, index in enumerate(indices):
            norms[index] = values[offset].reshape(norms[index].shape)
    return tuple(norms)


def _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach=None):
    from ..torch.installers.nn.norm_utils import _clip_grads_with_norm_ as clip
    parameters = [parameters] if isinstance(parameters, jt.Var) else list(parameters)
    if parameters:
        total_norm = total_norm.to(parameters[0].device)
    return clip(parameters, max_norm, total_norm, foreach)


def _clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, **kwargs):
    """Reduce offloaded shards' norms on their mesh before scaling CPU gradients."""
    from ..torch.installers.nn.extra_api import _grads_of, clip_grad_norm_
    from ..torch.grad import _clip_grads_with_norm_device, _get_total_norm_device

    params = [parameters] if isinstance(parameters, jt.Var) else list(parameters)
    if not any(getattr(getattr(p, "_jittor_fsdp2_state", None), "offload_params", False)
               for p in params):
        return clip_grad_norm_(params, max_norm, norm_type, error_if_nonfinite, **kwargs)
    grads = _grads_of(params)
    # NCCL cannot gather a CPU scalar. The mesh-aware foreach implementation
    # stages only the vector of local norms, keeping the shards on the host.
    norms = _foreach_norm(grads, norm_type) if grads else ()
    total = _get_total_norm_device(norms, norm_type, error_if_nonfinite)
    _clip_grads_with_norm_device(grads, max_norm, total)
    return total
