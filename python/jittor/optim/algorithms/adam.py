"""Adam-family optimizers."""

import jittor as jt
from ..._core.dtypes import dtype_name
from ..._runtime.dispatch import dispatch_context, register_kernel, select_kernel

from ..base import (
    Optimizer, _OPTIM_BATCH_UPDATE_VARS, _effective_device, _get_step_capture,
    _grad_matches_param, _normalize_param_group, _param_requires_grad,
    _state_buffer, _update_preserve_dtype,
)

_ORIG_UPDATE_PRESERVE_DTYPE = _update_preserve_dtype
_ORIG_VAR_UPDATE = jt.core.Var.update
_ORIG_VAR_OPTIMIZER_UPDATE = getattr(jt.core.Var, "_optimizer_update", None)


def _native_adamw_writers_intact(active):
    """True when canonical Var writers have not been patched, overridden, or subclassed."""
    if (_update_preserve_dtype is not _ORIG_UPDATE_PRESERVE_DTYPE
            or jt.core.Var.update is not _ORIG_VAR_UPDATE
            or getattr(jt.core.Var, "_optimizer_update", None) is not _ORIG_VAR_OPTIMIZER_UPDATE):
        return False
    var_cls = jt.core.Var
    for p, m, v, _, _ in active:
        for t in (p, m, v):
            if type(t) is not var_cls:
                return False
            d = getattr(t, "__dict__", None)
            if d and ("update" in d or "_optimizer_update" in d):
                return False
    return True


def _all_same_gpu_device(active):
    first = active[0][0]
    backend0 = dispatch_context(first).backend
    if backend0 not in ("cuda", "acl", "rocm"):
        return False
    pb0 = first.placement_backend
    dev0 = first.device_id
    eff0 = None
    for p, m, v, g, _ in active:
        for tensor in (p, m, v, g):
            if tensor.placement_backend == pb0 and tensor.device_id == dev0:
                continue
            if eff0 is None:
                eff0 = _effective_device(first)
            if (_effective_device(tensor) != eff0
                    or dispatch_context(tensor).backend != backend0):
                return False
    return True


_all_same_cuda_device = _all_same_gpu_device
_ACL_ADAMW_DT_F32 = jt.core.NanoString("float32")
_ACL_ADAMW_DT_BF16 = jt.core.NanoString("bfloat16")
_ACL_ADAMW_DT_F16 = jt.core.NanoString("float16")


def _supports_acl_fused_adamw(active):
    if not active:
        return False
    first = active[0][0]
    var_cls = jt.Var
    if not isinstance(first, var_cls):
        return False
    backend0 = dispatch_context(first).backend
    if backend0 not in ("cuda", "acl"):
        return False
    pb0 = first.placement_backend
    dev0 = first.device_id
    eff0 = None
    dt_f32 = _ACL_ADAMW_DT_F32
    dt_bf16 = _ACL_ADAMW_DT_BF16
    dt_f16 = _ACL_ADAMW_DT_F16
    for p, m, v, g, step_val in active:
        if (not isinstance(p, var_cls) or not isinstance(m, var_cls)
                or not isinstance(v, var_cls) or not isinstance(g, var_cls)
                or isinstance(step_val, var_cls)):
            return False
        if (p.placement_backend != pb0 or p.device_id != dev0
                or m.placement_backend != pb0 or m.device_id != dev0
                or v.placement_backend != pb0 or v.device_id != dev0
                or g.placement_backend != pb0 or g.device_id != dev0):
            if eff0 is None:
                eff0 = _effective_device(first)
            for tensor in (p, m, v, g):
                if (_effective_device(tensor) != eff0
                        or dispatch_context(tensor).backend != backend0):
                    return False
        if p.numel() <= 0:
            return False
        dt = p.dtype
        if (dt != dt_f32 and dt != dt_bf16 and dt != dt_f16) or m.dtype != dt or v.dtype != dt or g.dtype != dt:
            return False
        if not p._storage_is_contiguous():
            return False
    return True


def _acl_fused_adamw_updates(entries, lr, beta1, beta2, weight_decay, eps):
    from jittor.backends.acl.kernels.ops.adamw_op import fused_adamw_acl

    results = [None] * len(entries)
    buckets = {}
    for index, entry in enumerate(entries):
        # The fused op accepts one step and one parameter dtype per call.
        # Keep optimizer groups and per-parameter counters in their original order.
        key = (int(entry[4]), dtype_name(entry[0].dtype))
        buckets.setdefault(key, []).append((index,) + entry[:4])
    for (step_value, _), bucket in buckets.items():
        step = jt.array(float(step_value), dtype="float32").stop_grad()
        # Newly initialized moments are broadcast-zero views. The in-place
        # CANN update needs independent dense state; returned states are
        # published back to the optimizer below. Gradients are read-only and
        # may also arrive as broadcast/strided views.
        updated = fused_adamw_acl(
            [item[1] for item in bucket],
            [item[2] if item[2]._storage_is_contiguous() else item[2].contiguous() for item in bucket],
            [item[3] if item[3]._storage_is_contiguous() else item[3].contiguous() for item in bucket],
            [item[4] if item[4]._storage_is_contiguous() else item[4].contiguous() for item in bucket],
            step, lr, beta1, beta2, weight_decay, eps)
        for output_index, item in enumerate(bucket):
            results[item[0]] = tuple(
                values[output_index] for values in updated)
    return results


_acl_fused_adamw_updates._is_builtin_acl_fused_adamw = True
register_kernel(
    "optim.adamw_fused",
    "acl",
    _acl_fused_adamw_updates,
    supports=_supports_acl_fused_adamw,
)
# Publishes the CUDA `optim.adamw_fused` kernel by import, as sgd.py does for
# fused SGD.
from jittor.backends.cuda.kernels.optim import fused_adamw_cuda as _fused_adamw_cuda  # noqa: E402,F401


def _try_acl_adam_update(*args, **options):
    from jittor.backends.acl.kernels.ops.adam_update import try_tiled_adam_update
    return try_tiled_adam_update(*args, **options)


register_kernel("optim.adam_update_", "acl", _try_acl_adam_update, dtypes=("bfloat16",))


def apply_adam_update(param, grad, value, momentum, *, lr, eps, weight_decay,
                      betas, step, decoupled_weight_decay=False, torch_math=False):
    """Write one Adam step to retained state. The caller owns readers and counters.

    A kernel can decline before its first write. Once a write is possible, errors
    must propagate so the same step cannot be applied twice.
    """
    tensors = param, grad, value, momentum
    options = dict(lr=lr, eps=eps, weight_decay=weight_decay, betas=betas, step=step,
                   decoupled_weight_decay=decoupled_weight_decay, torch_math=torch_math)
    if torch_math:
        kernel = select_kernel("optim.adam_update_", *tensors)
        if kernel is not None:
            applied = kernel(*tensors, **options)
            if applied is True:
                return
            if applied is not False:
                raise TypeError("an in-place Adam kernel must return True or False")
    _update_preserve_dtype(param, adam_update(*tensors, **options))


def _torch_bias_correction(value, correction):
    # Form BF16 scalars through FP32 to avoid narrowing in the constructor.
    dtype = "float32" if dtype_name(value.dtype) == "bfloat16" else value.dtype
    return jt.array(correction, dtype=dtype).cast(value.dtype).stop_grad()


def _dense_cpu_moments(grad, value, momentum, b0, b1):
    """Fuse the FP32 moment passes for large contiguous CPU vectors."""
    if (len(grad.shape) != 1 or grad.numel() < 262144
            or not isinstance(b0, (int, float)) or not isinstance(b1, (int, float))
            or not all(x.placement_backend == 0 and dtype_name(x.dtype) == "float32"
                       and tuple(x.shape) == tuple(grad.shape) and x._storage_is_contiguous()
                       for x in (grad, value, momentum))):
        return False
    mean, variance = jt.code(
        [grad.shape] * 2, ["float32"] * 2, [grad, momentum, value],
        data={"b0": b0, "b1": b1, "a0": 1 - b0, "a1": 1 - b1},
        cpu_src="""
            const float b0 = data["b0"], b1 = data["b1"];
            const float a0 = data["a0"], a1 = data["a1"];
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < in0_shape0; ++i) {
                const float g = in0_p[i];
                // Round both summands separately, as in the unfused CPU path.
                const volatile float m0 = b0 * in1_p[i], m1 = a0 * g;
                const volatile float v0 = b1 * in2_p[i], v1 = a1 * (g * g);
                out0_p[i] = m0 + m1;
                out1_p[i] = v0 + v1;
            }
        """)
    _update_preserve_dtype(momentum, mean)
    _update_preserve_dtype(value, variance)
    return True


def adam_update(param, grad, value, momentum, *, lr, eps, weight_decay,
                betas, step, decoupled_weight_decay=False, torch_math=False):
    """Shared Adam arithmetic; callers own gradient sourcing and step counters.

    Native Adam historically puts epsilon before bias scaling. Torch and
    AdamW put it after scaling; keep that policy explicit at the call site.
    """
    b0, b1 = betas
    if weight_decay != 0 and decoupled_weight_decay:
        param = (param * (1 - lr * weight_decay)).cast(param.dtype)
    elif weight_decay != 0 or not torch_math and not decoupled_weight_decay:
        grad = grad + param * weight_decay
    is_complex = dtype_name(grad.dtype).startswith("complex")
    if is_complex and torch_math:
        # PyTorch updates complex parameters via componentwise real/imag second moments.
        grad_sq = (grad.real * grad.real + jt.unary(grad.imag * grad.imag, "as_imag")).cast(value.dtype)
    elif is_complex:
        grad_sq = (grad.real * grad.real + grad.imag * grad.imag).cast(value.dtype)
    else:
        grad_sq = grad * grad
    stable_state = torch_math and dispatch_context(param).backend == "cpu"
    if stable_state:
        # Checkpointed states and a live state's views can give the CPU fuser
        # different intermediate outputs. Prevent contraction across the state
        # summands, so identical gradients/state round alike in both graphs.
        # These are lazy materialization boundaries, not a graph-wide sync.
        grad.stop_fuse()
        if not _dense_cpu_moments(grad, value, momentum, b0, b1):
            old_m = (b0 * momentum).stop_fuse()
            new_m = ((1 - b0) * grad).stop_fuse()
            old_v = (b1 * value).stop_fuse()
            new_v = ((1 - b1) * grad_sq).stop_fuse()
            _update_preserve_dtype(momentum, old_m + new_m)
            _update_preserve_dtype(value, old_v + new_v)
        momentum.stop_fuse()
        value.stop_fuse()
    else:
        _update_preserve_dtype(momentum, b0 * momentum + (1 - b0) * grad)
        _update_preserve_dtype(value, b1 * value + (1 - b1) * grad_sq)
    if is_complex and torch_math:
        correction = (1 - b1 ** float(step)) ** 0.5
        step_scale = lr / (1 - b0 ** float(step))
        denom_r = jt.sqrt(value.real) / correction + eps
        denom_i = jt.sqrt(value.imag) / correction + eps
        upd_r = param.real - momentum.real * step_scale / denom_r
        upd_i = param.imag - momentum.imag * step_scale / denom_i
        return (upd_r + jt.unary(upd_i, "as_imag")).cast(param.dtype)
    v_for_sqrt = value.real if is_complex else value
    if torch_math or decoupled_weight_decay:
        correction = (1 - b1 ** float(step)) ** 0.5
        scalar = _torch_bias_correction(v_for_sqrt, correction) if torch_math else correction
        denom = jt.sqrt(v_for_sqrt) / scalar + eps
        return param - momentum * (lr / (1 - b0 ** float(step))) / denom
    step_size = lr * ((1 - b1 ** float(step)) ** 0.5) / (1 - b0 ** float(step))
    return param - momentum * step_size / (jt.sqrt(v_for_sqrt) + eps)


def _param_steps(pg):
    """Per-parameter completed step counts; seeds legacy groups from ``n_step``."""
    count = len(pg["params"])
    steps = pg.get("param_steps")
    if not isinstance(steps, list):
        steps = [int(pg.get("n_step", 0))] * count
        pg["param_steps"] = steps
    elif len(steps) < count:
        steps.extend([int(pg.get("n_step", 0))] * (count - len(steps)))
    return steps


def _restore_param_steps(optimizer, state):
    defaults = state.get("defaults") if isinstance(state, dict) else None
    if not isinstance(defaults, dict):
        return
    saved_groups = defaults.get("param_groups") or []
    for pg, saved in zip(optimizer.param_groups, saved_groups):
        if "param_steps" in saved:
            _param_steps(pg)
            continue
        pg["param_steps"] = [int(saved.get("n_step", 0))] * len(pg.get("params", []))


class Adam(Optimizer):
    """ Adam Optimizer.

    Example::

        optimizer = nn.Adam(model.parameters(), lr, eps=1e-8, betas=(0.9, 0.999))
        optimizer.step(loss)
    """
    def __init__(self, params, lr, eps=1e-8, betas=(0.9, 0.999), weight_decay=0):
        super().__init__(params, lr)
        self.eps = eps
        self.betas = betas
        self.weight_decay = weight_decay
        # assert weight_decay==0, "weight_decay is not supported yet"

        # initialize required arguments for each param_groups
        for pg in self.param_groups:
            values = pg["values"] = []
            m = pg["m"] = []
            for p in pg["params"]:
                values.append(_state_buffer(p))
                m.append(_state_buffer(p))
            pg["param_steps"] = [0] * len(pg["params"])

    def add_param_group(self, group):
        _normalize_param_group(group)
        self._apply_group_defaults(group)
        values = group["values"] = []
        m = group["m"] = []
        for p in group["params"]:
            values.append(_state_buffer(p))
            m.append(_state_buffer(p))
        group["param_steps"] = [0] * len(group["params"])
        self.param_groups.append(group)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        _restore_param_steps(self, state)

    def step(self, loss=None, retain_graph=False):
        self.pre_step(loss, retain_graph)
        jt.flags.node_order = 1
        absent = getattr(self, "_absent_grads", ())
        for pg in self.param_groups:
            param_steps = _param_steps(pg)
            # bias correction counts optimizer steps, not backward calls
            self._advance_step_count(pg)
            # get arguments from each param_groups
            lr = pg.get("lr", self.lr)
            eps = pg.get("eps", self.eps)
            weight_decay = pg.get("weight_decay", self.weight_decay)
            b0, b1 = pg.get("betas", self.betas)
            grads = pg.get("grads")
            if not grads:
                continue
            for i, (p, g, v, m) in enumerate(zip(pg["params"], grads, pg["values"], pg["m"])):
                if not _param_requires_grad(p) or not _grad_matches_param(p, g) or id(p) in absent:
                    continue
                param_steps[i] += 1
                apply_adam_update(
                    p, g, v, m, lr=lr, eps=eps, weight_decay=weight_decay,
                    betas=(b0, b1), step=float(param_steps[i]))
        self.post_step()


class AdamW(Optimizer):
    """ AdamW Optimizer.

    Example::

        optimizer = nn.AdamW(model.parameters(), lr, eps=1e-8, betas=(0.9, 0.999))
        optimizer.step(loss)
    """
    def __init__(self, params, lr, eps=1e-8, betas=(0.9, 0.999),
                 weight_decay=0, fused=None):
        super().__init__(params, lr)
        self.eps = eps
        self.betas = betas
        self.weight_decay = weight_decay
        self.fused = fused
        # assert weight_decay==0, "weight_decay is not supported yet"

        # initialize required arguments for each param_groups
        for pg in self.param_groups:
            values = pg["values"] = []
            m = pg["m"] = []
            for p in pg["params"]:
                values.append(_state_buffer(p))
                m.append(_state_buffer(p))
            pg["param_steps"] = [0] * len(pg["params"])

    def add_param_group(self, group):
        _normalize_param_group(group)
        self._apply_group_defaults(group)
        values = group["values"] = []
        m = group["m"] = []
        for p in group["params"]:
            values.append(_state_buffer(p))
            m.append(_state_buffer(p))
        group["param_steps"] = [0] * len(group["params"])
        self.param_groups.append(group)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        _restore_param_steps(self, state)

    def step(self, loss=None, retain_graph=False):
        self.pre_step(loss, retain_graph)
        absent = getattr(self, "_absent_grads", ())
        for pg in self.param_groups:
            param_steps = _param_steps(pg)
            # bias correction counts optimizer steps, not backward calls
            self._advance_step_count(pg)
            # get arguments from each param_groups
            lr = pg.get("lr", self.lr)
            eps = pg.get("eps", self.eps)
            weight_decay = pg.get("weight_decay", self.weight_decay)
            b0, b1 = pg.get("betas", self.betas)
            grads = pg.get("grads")
            if not grads:
                continue
            active_indices = [
                i for i, (p, g) in enumerate(zip(pg["params"], grads))
                if _param_requires_grad(p) and _grad_matches_param(p, g) and id(p) not in absent
            ]
            if not active_indices:
                continue
            requested_fused = pg.get("fused", self.fused)
            fused = None
            if requested_fused is not False:
                active = [
                    (pg["params"][i], pg["m"][i], pg["values"][i], pg["grads"][i], param_steps[i])
                    for i in active_indices
                ]
                if (
                    requested_fused is True
                    or (not isinstance(lr, jt.Var)
                        and _all_same_gpu_device(active))
                ):
                    candidate = select_kernel("optim.adamw_fused", active)
                    if candidate is not None and (
                        not isinstance(lr, jt.Var)
                        or getattr(candidate, "accepts_live_hyperparameters", False)
                    ):
                        fused = candidate
            if fused is not None:
                step_capture = _get_step_capture()
                if (not step_capture.active() and not step_capture.tracing()
                        and not isinstance(lr, jt.Var)
                        and getattr(fused, "_builtin_cuda_fused_adamw_identity", None) is fused
                        and _native_adamw_writers_intact(active)):
                    eager_adamw = getattr(jt.core, "_try_cuda_eager_fused_adamw", None)
                    if eager_adamw is not None:
                        with jt.no_grad():
                            if eager_adamw(active, float(lr), float(b0), float(b1),
                                           float(weight_decay), float(eps)):
                                for i in active_indices:
                                    param_steps[i] += 1
                                continue
                updates = fused(
                    active, lr, b0, b1, weight_decay, eps)
                copied = False
                # Providers may return single-pass iterators/generators; only
                # attempt speculative batch writeback on concrete sequences
                # when canonical Var writers are intact.
                if (_native_adamw_writers_intact(active)
                        and _OPTIM_BATCH_UPDATE_VARS is not None
                        and type(updates) in (list, tuple)
                        and len(updates) == len(active)):
                    targets = []
                    values = []
                    valid = True
                    for (p, m, v, _, _), triple in zip(active, updates):
                        if type(triple) not in (list, tuple) or len(triple) != 3:
                            valid = False
                            break
                        new_p, new_m, new_v = triple
                        targets.append(p); values.append(new_p)
                        targets.append(m); values.append(new_m)
                        targets.append(v); values.append(new_v)
                    if valid:
                        copied = _OPTIM_BATCH_UPDATE_VARS(targets, values, jt.core.Var)
                if copied:
                    for i, (p, _, _, _, _) in zip(active_indices, active):
                        param_steps[i] += 1
                        if p.is_stop_grad():
                            p.start_grad()
                else:
                    for i, ((p, m, v, _, _), (new_p, new_m, new_v)) in zip(
                            active_indices, zip(active, updates)):
                        _update_preserve_dtype(p, new_p)
                        _update_preserve_dtype(m, new_m)
                        _update_preserve_dtype(v, new_v)
                        param_steps[i] += 1
                        if p.is_stop_grad():
                            p.start_grad()
                continue
            for i in active_indices:
                p = pg["params"][i]
                g = pg["grads"][i]
                v = pg["values"][i]
                m = pg["m"][i]
                param_steps[i] += 1
                apply_adam_update(
                    p, g, v, m, lr=lr, eps=eps, weight_decay=weight_decay,
                    betas=(b0, b1), step=float(param_steps[i]),
                    decoupled_weight_decay=True)
        self.post_step()
