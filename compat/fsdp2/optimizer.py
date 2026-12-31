"""FSDP2 optimizer updates and local sharded state helpers."""

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor.optim.algorithms.adam import adam_update
from jittor.optim.algorithms.sgd import momentum_initialized_flags, sgd_update
from jittor.optim.base import _realign_state_buffers, _update_preserve_dtype

from . import common, grad_sync, shard
from .. import optimizer_kinds
from ..diagnostics import EXPECTED, swallowed
from ..torch.tensor_state import get_tensor_state
from ..torch.optimizer_api import (
    _sync_adam_group_params,
    _torch_param_steps as _optimizer_param_steps,
)


_EXPORTS = (
    "clear_fsdp_optimizer_grads",
    "_optimizer_param_steps",
    "_assign_preserve_trainability",
    "refresh_optimizer_fsdp_params",
    "_refresh_all_optimizer_fsdp_params",
    "_sgd_hparams",
    "_sgd_update_for_param",
    "_adam_hparams",
    "_adam_update_for_param",
    "_optimizer_kind",
    "optimizer_step",
    "sharded_sgd_step",
    "local_sharded_state_dict",
)


def clear_fsdp_optimizer_grads(opt):
    for pg in getattr(opt, "param_groups", []):
        grads = pg.get("grads")
        if grads is None:
            continue
        for i, param in enumerate(pg.get("params", [])):
            if i < len(grads) and shard.is_fsdp_managed_param(param):
                grads[i] = None


def _assign_preserve_trainability(target, value, was_trainable=None):
    if was_trainable is None:
        was_trainable = not target.is_stop_grad()
    target.assign(value)
    if was_trainable and target.is_stop_grad():
        target.start_grad()
    elif not was_trainable and not target.is_stop_grad():
        target.stop_grad()
    return target


def refresh_optimizer_fsdp_params(opt, state_ids=None):
    for pg in getattr(opt, "param_groups", []):
        params = pg.get("params", [])
        replacements = []
        for i, param in enumerate(list(params)):
            state, entry = shard._fsdp_param_entry(param)
            if state is None or state_ids is not None and id(state) not in state_ids:
                continue
            current = getattr(entry, "public_param", entry.shard)
            if param is not current:
                replacements.append((param, current))
                params[i] = current
        # A new shard view represents the same parameter, not a fresh Adam
        # slot. Reuse ordinary reordering logic while releasing the old views.
        _sync_adam_group_params(pg, replacements=replacements)
        if replacements:
            view = getattr(opt, "_torch_state_view", None)
            if view is not None:
                view._rebind(replacements)


def _refresh_all_optimizer_fsdp_params(states, current=None):
    state_ids = {id(state) for state in states}
    seen = set()
    for ref in get_tensor_state(jt).active_optimizers:
        opt = ref() if callable(ref) else ref
        if opt is None or id(opt) in seen:
            continue
        seen.add(id(opt))
        refresh_optimizer_fsdp_params(opt, state_ids)
    if current is not None and id(current) not in seen:
        refresh_optimizer_fsdp_params(current, state_ids)


def _sgd_hparams(opt, pg):
    return (
        pg.get("lr", getattr(opt, "lr", 0.0)),
        pg.get("momentum", getattr(opt, "momentum", 0.0)),
        pg.get("weight_decay", getattr(opt, "weight_decay", 0.0)),
        pg.get("dampening", getattr(opt, "dampening", 0.0)),
        pg.get("nesterov", getattr(opt, "nesterov", False)),
        bool(pg.get("maximize", getattr(opt, "maximize", False))),
    )


def _sgd_update_for_param(opt, pg, state, entry, param, grad, value, *, index):
    """Update one shard; ``index`` is the parameter's slot in ``pg``.

    Whether this is the momentum buffer's first update is the group's
    per-buffer flag, not the parameter's step count: a parameter stepped
    without momentum earlier still seeds its buffer when momentum starts.
    """
    lr, momentum, weight_decay, dampening, nesterov, maximize = _sgd_hparams(opt, pg)
    initialized = momentum_initialized_flags(pg)
    if not isinstance(value, jt.Var) or list(value.shape) != list(param.shape):
        value = jt.zeros_like(param).stop_grad()
    updated = sgd_update(
        param, grad, value, lr=lr, momentum=momentum, weight_decay=weight_decay,
        dampening=dampening, nesterov=nesterov, maximize=maximize,
        momentum_initialized=initialized[index], torch_math=getattr(opt, "torch_math", False))
    if momentum != 0 or nesterov:
        initialized[index] = True
    return updated.stop_grad(), value


def _adam_hparams(opt, pg):
    return (
        pg.get("lr", getattr(opt, "lr", 0.0)),
        pg.get("eps", getattr(opt, "eps", 1e-8)),
        pg.get("weight_decay", getattr(opt, "weight_decay", 0.0)),
        pg.get("betas", getattr(opt, "betas", (0.9, 0.999))),
    )


def _cpu_adamw_shard(param, grad, value, momentum, lr, eps, weight_decay, betas, step):
    """Compute dense FP32 shard updates without materializing each summand."""
    b0, b1 = betas
    step = float(step)
    inputs = [param, grad, value, momentum]
    # Preserve the separate rounding boundaries of the Torch CPU state
    # update. In particular, do not fuse a moment product into its sum.
    updated, variance, mean = jt.code(
        [param.shape] * 3, ["float32"] * 3, inputs,
        data={"decay": 1 - lr * weight_decay, "scale": lr / (1 - b0 ** step),
              "correction": (1 - b1 ** step) ** 0.5, "eps": eps,
              "b0": b0, "b1": b1, "a0": 1 - b0, "a1": 1 - b1},
        cpu_src="""
            const float decay = data["decay"], scale = data["scale"];
            const float correction = data["correction"], eps = data["eps"];
            const float b0 = data["b0"], b1 = data["b1"];
            const float a0 = data["a0"], a1 = data["a1"];
            // Small shards still benefit from fusion, without waking a team.
            #pragma omp parallel for schedule(static) if(in0_shape0 >= 262144)
            for (int64_t i = 0; i < in0_shape0; ++i) {
                const float g = in1_p[i];
                const volatile float m0 = b0 * in3_p[i], m1 = a0 * g;
                const volatile float v0 = b1 * in2_p[i], v1 = a1 * (g * g);
                const float m = m0 + m1, v = v0 + v1;
                out2_p[i] = m;
                out1_p[i] = v;
                const float delta = m * scale / (sqrtf(v) / correction + eps);
                // Match adam_update's FP32 rounding before addcdiv_.
                const volatile float decayed = in0_p[i] * decay;
                out0_p[i] = decayed - delta;
            }
        """)
    _update_preserve_dtype(value, variance)
    _update_preserve_dtype(momentum, mean)
    return updated.stop_grad(), value, momentum


def _adam_update_for_param(opt, pg, param, grad, value, momentum, *,
                           decoupled_weight_decay, n_step):
    lr, eps, weight_decay, betas = _adam_hparams(opt, pg)
    if not isinstance(value, jt.Var) or list(value.shape) != list(param.shape):
        value = jt.zeros_like(param).stop_grad()
    if not isinstance(momentum, jt.Var) or list(momentum.shape) != list(param.shape):
        momentum = jt.zeros_like(param).stop_grad()
    if (decoupled_weight_decay and param.placement_backend == 0
            and len(param.shape) == 1 and param.numel() > 0
            # The fused path publishes the two moments in reverse order.
            and value.id != momentum.id
            and all(isinstance(x, (int, float)) for x in (lr, eps, weight_decay, *betas))
            and all(x.placement_backend == 0 and dtype_name(x.dtype) == "float32"
                    and tuple(x.shape) == tuple(param.shape) and x._storage_is_contiguous()
                    for x in (param, grad, value, momentum))):
        return _cpu_adamw_shard(param, grad, value, momentum, lr, eps, weight_decay, betas, n_step)
    updated = adam_update(
        param, grad, value, momentum, lr=lr, eps=eps, weight_decay=weight_decay,
        betas=betas, step=n_step, decoupled_weight_decay=decoupled_weight_decay,
        torch_math=True)
    return updated.stop_grad(), value, momentum


#: The update rules this module implements against a shard. Anything else has
#: to refuse: applying one of these three to an optimizer that implements a
#: different rule would train the model with arithmetic nobody asked for.
_SHARDED_KINDS = ("sgd", "adam", "adamw")


def _unsupported_optimizer_message(opt, kind):
    """Say which of the three reasons this optimizer cannot be stepped.

    The old message was `FSDP2 optimizer step is not implemented for <name>`
    for all of them, which does not distinguish "write one" from "your
    subclass was being ignored until now".
    """
    name = type(opt).__name__
    loose = optimizer_kinds.kind_of(opt)
    if loose is None:
        return (
            "FSDP2 cannot step %s: it does not inherit any update rule FSDP2 "
            "can apply to a shard (%s). Wrap it so the sharded parameters are "
            "stepped by an optimizer that does, or run without fully_shard."
            % (name, ", ".join(_SHARDED_KINDS)))
    if kind is None:
        return (
            "FSDP2 cannot step %s: it inherits from the %s optimizer but "
            "overrides step(), so it defines its own update rule. FSDP2 would "
            "have to apply the base %s update to the shards instead, which "
            "would silently train the model with arithmetic %s does not "
            "implement. (Until this check existed, that is exactly what "
            "happened.)" % (name, loose, loose, name))
    return (
        "FSDP2 cannot step %s: the %s update rule is not implemented against a "
        "shard, only %s are." % (name, kind, ", ".join(_SHARDED_KINDS)))


def _optimizer_kind(opt):
    """Safe algorithm for a direct call that has not entered a base step."""
    return optimizer_kinds.kind_of(opt, require_unmodified_step=True)


def optimizer_step(opt, loss=None, retain_graph=False, *, native_kind=None):
    """Apply one torch-style optimizer step for FSDP-managed parameters.

    Returns True when the optimizer contained FSDP parameters.  FSDP gradients are
    consumed from ``loss.backward()`` state when ``loss`` is None; passing a loss
    keeps Jittor's ``optimizer.step(loss)`` shortcut working for simple scripts.
    Non-FSDP parameters are intentionally left untouched so the caller can run the
    original optimizer step for them.
    """
    states = grad_sync._fsdp_states_from_optimizers([opt])
    if not states:
        return False
    if loss is not None:
        grad_by_id = {}
        targets = grad_sync.collect_fsdp_full_params_for_backward([opt])
        if targets:
            grads = jt.core.grad_optional(loss, targets, retain_graph)
            grad_by_id.update({id(p): g for p, g in zip(targets, grads)
                               if g is not None})
        grad_sync.fill_fsdp_optimizer_grads_from_grad_map([opt], grad_by_id)

    grad_sync._sync_visible_full_grads_to_optimizer(opt)

    # An installed base-step adapter may identify the algorithm after a
    # custom subclass called super().step(). Direct calls remain strict:
    # bypassing a user's override must never silently apply base arithmetic.
    kind = _optimizer_kind(opt) if native_kind is None else native_kind
    if native_kind is not None and optimizer_kinds.kind_of(opt) != native_kind:
        raise ValueError("FSDP native optimizer adapter does not match its base algorithm")
    if kind not in _SHARDED_KINDS:
        raise NotImplementedError(_unsupported_optimizer_message(opt, kind))
    # FSDP takes the native optimizer step path directly, so it bypasses the
    # regular Optimizer.pre_step() hook that realigns lazily-created state
    # buffers after a parameter moves between CPU and CUDA. Keep moment and
    # variance buffers on the current local shard before mixed-precision math.
    _realign_state_buffers(getattr(opt, "param_groups", ()),
                           getattr(opt, "_on_state_realign", None))
    has_fsdp_grad = False
    for pg in getattr(opt, "param_groups", []):
        grads = pg.get("grads") or []
        for i, param in enumerate(pg.get("params", [])):
            if not shard.is_fsdp_managed_param(param):
                continue
            grad = grads[i] if i < len(grads) else None
            if not isinstance(grad, jt.Var):
                grad = getattr(param, "_torch_grad", None)
            if isinstance(grad, jt.Var):
                has_fsdp_grad = True
                break
        if has_fsdp_grad:
            break
    if has_fsdp_grad:
        if not getattr(opt, "_torch_backward_advanced_n_step", False):
            opt.n_step = int(getattr(opt, "n_step", 0)) + 1
        object.__setattr__(opt, "_torch_backward_advanced_n_step", True)

    jt.flags.node_order = 1
    flat_updates = {}
    flat_public_grads = {}
    flat_inplace_states = set()
    flat_ready_states = set()
    pending_flat_writes = []
    pending_flat_numel = 0
    _FLAT_WRITE_CHUNK_NUMEL = 16 * 1024 * 1024

    def _flush_pending_flat_writes():
        nonlocal pending_flat_numel
        if not pending_flat_writes:
            return
        to_sync = []
        targets = []
        for state, local_start, local_len, new_param, new_value, new_momentum in pending_flat_writes:
            to_sync.append(new_param)
            if isinstance(new_value, jt.Var):
                to_sync.append(new_value)
            if isinstance(new_momentum, jt.Var):
                to_sync.append(new_momentum)
            with common._frontend_scope(state), jt.no_grad():
                target = common._slice_flat(
                    state.true_fsdp_flat_shard, local_start, local_len)
            targets.append(target)
            to_sync.append(target)
        jt.sync(to_sync)
        for (state, _, _, new_param, _, _), target in zip(pending_flat_writes, targets):
            with common._frontend_scope(state), jt.no_grad():
                target._copy_into(common._flatten_var(new_param).stop_grad())
            flat_inplace_states.add(id(state))
        pending_flat_writes.clear()
        pending_flat_numel = 0

    entry_trainable = {
        (id(state), id(entry)): not entry.shard.is_stop_grad()
        for state in states for entry in state.true_fsdp_params
    }
    flat_trainable = {
        id(state): not state.true_fsdp_flat_shard.is_stop_grad()
        for state in states if getattr(state, "true_fsdp_flat", False)
    }
    for state in states:
        if getattr(state, "true_fsdp_flat", False):
            state.true_fsdp_flat_shard.sync()
            if state.true_fsdp_flat_shard._storage_is_contiguous():
                flat_ready_states.add(id(state))
    for pg in getattr(opt, "param_groups", []):
        grads = pg.get("grads") or []
        param_steps = _optimizer_param_steps(pg)
        values = pg.get("values")
        if values is None:
            values = pg["values"] = [None] * len(pg.get("params", []))
        while len(values) < len(pg.get("params", [])):
            values.append(None)
        momentums = pg.get("m")
        if momentums is None and kind in ("adam", "adamw"):
            momentums = pg["m"] = [None] * len(pg.get("params", []))
        if momentums is not None:
            while len(momentums) < len(pg.get("params", [])):
                momentums.append(None)

        acl_fused_handled = set()
        decoupled_pg = (
            kind == "adamw"
            or (kind == "adam" and bool(pg.get("decoupled_weight_decay",
                                               getattr(opt, "decoupled_weight_decay", False))))
        )
        if (decoupled_pg and common._is_acl_active()
                and pg.get("fused", getattr(opt, "fused", None)) is not False):
            lr_pg, eps_pg, wd_pg, betas_pg = _adam_hparams(opt, pg)
            if all(isinstance(x, (int, float)) for x in (lr_pg, eps_pg, wd_pg, *betas_pg)):
                from jittor._runtime.dispatch import select_kernel as _select_kernel
                b0_pg, b1_pg = betas_pg
                cand_meta = []
                cand_active = []
                for idx_i, p_cand in enumerate(pg.get("params", [])):
                    st_c, en_c = shard._fsdp_param_entry(p_cand)
                    if st_c is None:
                        continue
                    g_c = grads[idx_i] if idx_i < len(grads) else None
                    if not isinstance(g_c, jt.Var):
                        g_c = getattr(p_cand, "_torch_grad", None)
                    if not isinstance(g_c, jt.Var):
                        continue
                    p_s = en_c.shard
                    if p_s.numel() <= 0 or not p_s._storage_is_contiguous():
                        continue
                    v_s = values[idx_i]
                    if not isinstance(v_s, jt.Var) or list(v_s.shape) != list(p_s.shape):
                        v_s = jt.zeros_like(p_s).stop_grad()
                        values[idx_i] = v_s
                    m_s = momentums[idx_i]
                    if not isinstance(m_s, jt.Var) or list(m_s.shape) != list(p_s.shape):
                        m_s = jt.zeros_like(p_s).stop_grad()
                        momentums[idx_i] = m_s
                    if p_s.dtype == m_s.dtype == v_s.dtype == g_c.dtype:
                        cand_meta.append((idx_i, st_c, en_c, g_c))
                        cand_active.append((p_s, m_s, v_s, g_c, int(param_steps[idx_i])))
                if cand_active:
                    fused_fn = _select_kernel("optim.adamw_fused", cand_active)
                    if fused_fn is not None:
                        _ACL_FUSED_CHUNK = 64 * 1024 * 1024
                        ch_start = 0
                        while ch_start < len(cand_active):
                            ch_end = ch_start
                            ch_num = 0
                            while ch_end < len(cand_active):
                                n_e = int(cand_active[ch_end][0].numel())
                                if ch_end > ch_start and ch_num + n_e > _ACL_FUSED_CHUNK:
                                    break
                                ch_num += n_e
                                ch_end += 1
                            with jt.no_grad():
                                sub_out = fused_fn(
                                    cand_active[ch_start:ch_end],
                                    lr_pg, b0_pg, b1_pg, wd_pg, eps_pg,
                                )
                            for (idx_i, st_c, en_c, g_c), (np_v, nm_v, nv_v) in zip(
                                    cand_meta[ch_start:ch_end], sub_out):
                                acl_fused_handled.add(idx_i)
                                param_steps[idx_i] = int(param_steps[idx_i]) + 1
                                new_param = np_v.stop_grad()
                                new_value = nv_v.stop_grad()
                                new_momentum = nm_v.stop_grad()
                                values[idx_i] = new_value
                                momentums[idx_i] = new_momentum
                                if getattr(st_c, "true_fsdp_flat", False):
                                    key = (id(st_c), id(en_c))
                                    flat_public_grads[key] = g_c
                                    local_start, local_len = shard._flat_local_overlap(st_c, en_c)
                                    if (id(st_c) in flat_ready_states and local_len > 0
                                            and str(new_param.dtype) == str(st_c.true_fsdp_flat_shard.dtype)
                                            and common._param_numel(new_param) == local_len):
                                        pending_flat_writes.append(
                                            (st_c, local_start, local_len, new_param, new_value, new_momentum))
                                        pending_flat_numel += local_len
                                    else:
                                        flat_updates[key] = new_param
                                else:
                                    _assign_preserve_trainability(
                                        en_c.shard, new_param,
                                        entry_trainable[(id(st_c), id(en_c))])
                                    object.__setattr__(en_c.shard, "_torch_grad", g_c)
                                    object.__setattr__(en_c.owner, en_c.attr, en_c.shard)
                                    en_c.full_param = None
                            _flush_pending_flat_writes()
                            ch_start = ch_end

        for i, param in enumerate(pg.get("params", [])):
            if i in acl_fused_handled:
                continue
            state, entry = shard._fsdp_param_entry(param)
            if state is None:
                continue
            grad = grads[i] if i < len(grads) else None
            if not isinstance(grad, jt.Var):
                grad = getattr(param, "_torch_grad", None)
            if not isinstance(grad, jt.Var):
                continue
            param_steps[i] = int(param_steps[i]) + 1
            if kind == "sgd":
                new_param, new_value = _sgd_update_for_param(
                    opt, pg, state, entry, entry.shard, grad, values[i],
                    index=i)
                values[i] = new_value
                new_momentum = None
            else:
                decoupled = (
                    kind == "adamw"
                    or bool(pg.get("decoupled_weight_decay",
                                   getattr(opt, "decoupled_weight_decay", False)))
                )
                new_param, new_value, new_momentum = _adam_update_for_param(
                    opt, pg, entry.shard, grad, values[i], momentums[i],
                    decoupled_weight_decay=decoupled,
                    n_step=param_steps[i])
                values[i] = new_value
                momentums[i] = new_momentum
            if getattr(state, "true_fsdp_flat", False):
                key = (id(state), id(entry))
                flat_public_grads[key] = grad
                local_start, local_len = shard._flat_local_overlap(state, entry)
                if (id(state) in flat_ready_states and local_len > 0
                        and str(new_param.dtype) == str(state.true_fsdp_flat_shard.dtype)
                        and common._param_numel(new_param) == local_len):
                    pending_flat_writes.append(
                        (state, local_start, local_len, new_param, new_value, new_momentum))
                    pending_flat_numel += local_len
                    if pending_flat_numel >= _FLAT_WRITE_CHUNK_NUMEL:
                        _flush_pending_flat_writes()
                else:
                    flat_updates[key] = new_param
            else:
                entry.public_storage = None
                _assign_preserve_trainability(
                    entry.shard, new_param,
                    entry_trainable[(id(state), id(entry))])
                object.__setattr__(entry.shard, "_torch_grad", grad)
                shard._bind_entry_aliases(entry, shard._public_shard(state, entry))
                entry.full_param = None
    _flush_pending_flat_writes()

    for state in states:
        if not getattr(state, "true_fsdp_flat", False):
            continue
        state_updates = {
            k: v for k, v in flat_updates.items() if k[0] == id(state)
        }
        if state_updates:
            parts = []
            real_numel = 0
            for entry in state.true_fsdp_params:
                key = (id(state), id(entry))
                part = state_updates.get(key, entry.shard)
                part_numel = common._param_numel(part)
                if part_numel:
                    parts.append(common._flatten_var(part))
                    real_numel += part_numel
            if real_numel < int(state.true_fsdp_flat_shard_numel):
                parts.append(state.true_fsdp_flat_shard[real_numel:])
            if parts:
                new_flat = parts[0] if len(parts) == 1 else jt.concat(parts, dim=0)
                _assign_preserve_trainability(
                    state.true_fsdp_flat_shard, new_flat.stop_grad(),
                    flat_trainable[id(state)])
                state.true_fsdp_flat_shard.sync()
                shard._refresh_flat_entry_shards(state)
        elif id(state) in flat_inplace_states:
            if flat_trainable[id(state)] and state.true_fsdp_flat_shard.is_stop_grad():
                state.true_fsdp_flat_shard.start_grad()
            elif not flat_trainable[id(state)] and not state.true_fsdp_flat_shard.is_stop_grad():
                state.true_fsdp_flat_shard.stop_grad()
            state.true_fsdp_flat_shard.sync()
            shard._refresh_flat_entry_shards(state)
        for entry in state.true_fsdp_params:
            key = (id(state), id(entry))
            was_trainable = entry_trainable[key]
            if was_trainable and entry.shard.is_stop_grad():
                entry.shard.start_grad()
            elif not was_trainable and not entry.shard.is_stop_grad():
                entry.shard.stop_grad()
            grad = flat_public_grads.get(key)
            if isinstance(grad, jt.Var):
                object.__setattr__(entry.shard, "_torch_grad", grad)
            shard._bind_entry_aliases(entry, shard._public_shard(state, entry))
            entry.full_param = None
        state.true_fsdp_unsharded = False

    for state in states:
        state.true_fsdp_unsharded = False
    _refresh_all_optimizer_fsdp_params(states, opt)
    try:
        opt._build_grad_map()
    except EXPECTED as exc:
        swallowed("fsdp2/optimizer.py optimizer_step: opt._build_grad_map()", exc)
    return True


def sharded_sgd_step(module, loss, lr=1e-4, *, divide_by_world_size=True):
    state = getattr(module, "_fsdp_state", None)
    if state is None or not getattr(state, "true_fsdp_initialized", False):
        params = list(module.parameters())
        grads = jt.grad(loss, params)
        for p, g in zip(params, grads):
            p.assign(p - g * lr)
        return grads
    grads = grad_sync.sync_sharded_grads(
        module, loss, divide_by_world_size=divide_by_world_size)
    if getattr(state, "true_fsdp_flat", False):
        flat_grad = getattr(state, "true_fsdp_last_flat_grad", None)
        if flat_grad is None:
            raise RuntimeError("true FSDP2 flat gradient was not produced")
        flat_was_trainable = not state.true_fsdp_flat_shard.is_stop_grad()
        entry_trainable = [not entry.shard.is_stop_grad()
                           for entry in state.true_fsdp_params]
        _assign_preserve_trainability(
            state.true_fsdp_flat_shard,
            (state.true_fsdp_flat_shard - flat_grad * lr).stop_grad(),
            flat_was_trainable)
        shard._refresh_flat_entry_shards(state)
        for entry, was_trainable in zip(state.true_fsdp_params, entry_trainable):
            if was_trainable and entry.shard.is_stop_grad():
                entry.shard.start_grad()
            shard._bind_entry_aliases(entry, shard._public_shard(state, entry))
            entry.full_param = None
        state.true_fsdp_unsharded = False
        return grads
    for entry, grad in zip(state.true_fsdp_params, grads):
        entry.public_storage = None
        _assign_preserve_trainability(
            entry.shard, (entry.shard - grad * lr).stop_grad())
        shard._bind_entry_aliases(entry, shard._public_shard(state, entry))
        entry.full_param = None
    state.true_fsdp_unsharded = False
    return grads


def local_sharded_state_dict(module):
    state = getattr(module, "_fsdp_state", None)
    if state is None or not getattr(state, "true_fsdp_initialized", False):
        return module.state_dict()
    return {entry.name: entry.shard for entry in state.true_fsdp_params}
