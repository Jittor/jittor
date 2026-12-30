"""Adam-family optimizers."""

import jittor as jt
from ..._core.dtypes import dtype_name
from ..._runtime.dispatch import dispatch_context, register_kernel, select_kernel

from ..base import (
    Optimizer, _OPTIM_BATCH_UPDATE_VARS, _effective_device, _get_step_capture,
    _grad_matches_param, _normalize_param_group, _param_requires_grad,
    _state_buffer, _update_many_preserve_dtype, _update_preserve_dtype,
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


def _is_live_adam_header(lr):
    """True iff ``lr`` is a multi-element live capture header, not a scalar tensor LR."""
    return (
        isinstance(lr, jt.Var)
        and (
            getattr(lr, "_step_capture_live_header", False)
            or (lr.ndim == 1 and int(lr.numel()) in (2, 3, 7))
        )
    )


def _acl_fused_adamw_updates(entries, lr, beta1, beta2, weight_decay, eps):
    from jittor._core.var import device_scope_like
    from jittor.backends.acl.kernels.ops.adamw_op import fused_adamw_acl

    hyper = lr if _is_live_adam_header(lr) else None
    scalar_lr_var = lr if (hyper is None and isinstance(lr, jt.Var)) else None
    if scalar_lr_var is not None and int(scalar_lr_var.numel()) != 1:
        raise ValueError(
            f"ACL fused AdamW expects scalar LR or live header of length 2/3/7, got shape {tuple(scalar_lr_var.shape)}"
        )
    results = [None] * len(entries)
    buckets = {}
    for index, entry in enumerate(entries):
        dev_key = _effective_device(entry[0])
        key = (dev_key, dtype_name(entry[0].dtype), 0 if hyper is not None else int(entry[4]))
        buckets.setdefault(key, []).append((index,) + entry[:4])
    for (dev_key, _, step_value), bucket in buckets.items():
        if hyper is not None:
            step = hyper if (dev_key < 0 or int(getattr(hyper, "device_id", -1)) == dev_key) else hyper.to_device(dev_key)
            lr_val = 0.0
        elif scalar_lr_var is not None:
            # Normal 0-D / 1-element scalar tensor LR (e.g. jt.array(1e-2) or
            # torch.tensor(1e-2)): pack into a 2-element device header
            # [step_1based, lr] on the bucket's ACL device instead of
            # misclassifying it as a captured step counter with lr_val=0.0.
            with device_scope_like(bucket[0][1], prefer_reference=True):
                step_1based = jt.array([float(step_value + 1)], dtype="float32").stop_grad()
                lr_1d = scalar_lr_var.float32().reshape((1,)).stop_grad()
                if dev_key >= 0 and (
                    int(getattr(lr_1d, "placement_backend", -1)) == 0
                    or int(getattr(lr_1d, "device_id", -1)) != dev_key
                ):
                    lr_1d = lr_1d.to_device(dev_key)
                step = jt.concat([step_1based, lr_1d], dim=0).stop_grad()
            lr_val = 0.0
        else:
            # CANN aclnnApplyAdamWV2 treats step as 0-based (increments step ->
            # step + 1 internally for bias correction), matching
            # test_native_fused_adamw_bfloat16_two_steps.
            step = jt.array(float(step_value), dtype="float32").stop_grad()
            lr_val = float(lr)
        # Newly initialized moments are broadcast-zero views. The in-place
        # CANN update needs independent dense state; returned states are
        # published back to the optimizer below. Gradients are read-only and
        # may also arrive as broadcast/strided views.
        updated = fused_adamw_acl(
            [item[1] for item in bucket],
            [item[2] if item[2]._storage_is_contiguous() else item[2].contiguous() for item in bucket],
            [item[3] if item[3]._storage_is_contiguous() else item[3].contiguous() for item in bucket],
            [item[4] if item[4]._storage_is_contiguous() else item[4].contiguous() for item in bucket],
            step, lr_val, beta1, beta2, weight_decay, eps)
        for output_index, item in enumerate(bucket):
            results[item[0]] = tuple(
                values[output_index] for values in updated)
    return results


_acl_fused_adamw_updates.accepts_live_step = True
_acl_fused_adamw_updates.accepts_live_hyperparameters = True
_acl_fused_adamw_updates.live_hyperparameter_dtype = "float32"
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


# Pass the tensor table by value. 64 entries fit the 4 KiB launch argument
# limit even on pre-12.1 CUDA, without allocating device pointer tables.
_ADAM_BATCH = 64
_ADAM_HEADER = r"""
struct AdamScalars {
    float b0, b1, a0, a1, wd, eps, scale, correction;
};
template<class T> struct AdamRow {
    T *p, *m, *v;
    const T *g;
    int64_t size;
    unsigned int first;
};
template<class T> struct AdamBatch {
    AdamRow<T> rows[64];
    int count;
};

template<class T>
__global__ static void coupled_adam(const AdamBatch<T> batch, AdamScalars s,
                                    const float* live, bool maximize, bool torch_math,
                                    bool backend_math) {
    if (live) s = *reinterpret_cast<const AdamScalars*>(live);
    int k = 0;
    while (k+1 < batch.count && batch.rows[k+1].first <= blockIdx.x) ++k;
    const auto& row = batch.rows[k];
    int64_t i = int64_t(blockIdx.x - row.first) * blockDim.x + threadIdx.x;
    if (i >= row.size) return;
    T p = row.p[i], g = row.g[i];
    if (maximize) g = -g;
    if (!torch_math || s.wd != 0) g = g + T(float(p) * s.wd);
    T m = T(float(row.m[i]) * s.b0) + T(float(g) * s.a0);
    T v = T(float(row.v[i]) * s.b1) + T(float(g * g) * s.a1);
    row.m[i] = m;
    row.v[i] = v;
    // Under the backend policy scalar pointwise NVRTC kernels use rounded
    // sqrt and division, but the NVCC code op can inherit --use_fast_math.
    // Keep the same moment contractions and round only the native FP32 step.
    if (std::is_same<T, float>::value && !torch_math && backend_math) {
        float denom = __fsqrt_rn(float(v)) + s.eps;
        row.p[i] = T(float(p) - __fdiv_rn(float(m) * s.scale, denom));
        return;
    }
    T root = T(sqrtf(float(v)));
    if (torch_math) root = root / T(s.correction);
    // Native scalar addition promotes to float before rounding back.
    T denom = torch_math ? root + T(s.eps) : T(float(root) + s.eps);
    if (torch_math && std::is_same<T, jittor::float16>::value) {
        row.p[i] = T(float(p) - (float(m) * s.scale) / float(denom));
        return;
    }
    row.p[i] = p - T(float(m) * s.scale) / denom;
}
"""

_ADAM_SRC = r"""
    AdamBatch<out0_type> batch{};
    batch.count = _outputs.size() / 3;
    unsigned int blocks = 0;
    for (int i = 0; i < batch.count; ++i) {
        auto p = _outputs[3*i];
        batch.rows[i] = {p->ptr<out0_type>(), _outputs[3*i+1]->ptr<out0_type>(),
                         _outputs[3*i+2]->ptr<out0_type>(), _inputs[i]->ptr<out0_type>(),
                         p->num, blocks};
        blocks += static_cast<unsigned int>((p->num + 255) / 256);
    }
    AdamScalars s{};
    const float* live = nullptr;
    if (data["live"]) live = _inputs.back()->ptr<float>();
    else s = {float(data["b0"]), float(data["b1"]), float(data["a0"]), float(data["a1"]),
              float(data["wd"]), float(data["eps"]), float(data["scale"]), float(data["correction"])};
    if (blocks) coupled_adam<<<blocks, 256>>>(
        batch, s, live, data["maximize"], data["torch_math"], data["backend_math"]);
"""


def _adam_scalars(step, lr, betas, wd, eps, torch_math=True):
    b0, b1 = betas
    correction = (1 - b1 ** float(step)) ** .5
    scale = (lr if torch_math else lr * correction) / (1 - b0 ** float(step))
    return b0, b1, 1 - b0, 1 - b1, wd, eps, scale, correction


_PENDING_VIEW_PRODUCERS = frozenset((
    "getitem", "strided_view", "reshape", "transpose",
    "reinterpret_view", "indexed_storage_write",
))


def _has_pending_storage_view(tensor):
    cur = tensor
    for _ in range(8):
        prod = cur._producer_name()
        if not prod:
            return False
        if prod in _PENDING_VIEW_PRODUCERS:
            return True
        if prod not in ("clone", "tape"):
            return False
        cur = cur._input(0)
        if cur is None:
            return False
    return True


def _supports_cuda_adam(entries):
    if not _fused_adamw_cuda._supports(entries):
        return False
    # Overlapping writable storage or gradient/write overlaps (allocated or
    # pending) would turn sequential per-parameter updates into a CUDA race.
    seen_vars = set()
    write_ranges = []
    grad_ranges = []
    unalloc_writes = []
    unalloc_grads = []
    total_blocks = 0
    for p, m, v, g, _ in entries:
        n = p.numel()
        if (not g._storage_is_contiguous() or m.numel() != n
                or v.numel() != n or g.numel() != n):
            return False
        total_blocks += (n + 255) // 256
        if total_blocks > 0x7fffffff:
            return False
        for t in (p, m, v):
            if t._has_view_provenance():
                return False
            vp = t.var_ptr
            if vp in seen_vars:
                return False
            seen_vars.add(vp)
            ptr = t._mem_ptr_now
            if ptr:
                if n:
                    write_ranges.append((ptr, ptr + t.nbytes))
            else:
                if _has_pending_storage_view(t):
                    return False
                unalloc_writes.append(t)
    for _, _, _, g, _ in entries:
        if g.var_ptr in seen_vars:
            return False
        gptr = g._mem_ptr_now
        if gptr:
            if g.numel():
                grad_ranges.append((gptr, gptr + g.nbytes))
        else:
            if g._has_view_provenance():
                return False
            cur = g
            for _ in range(8):
                prod = cur._producer_name()
                if not prod:
                    break
                if prod in ("getitem", "strided_view", "indexed_storage_write"):
                    return False
                if prod not in ("clone", "tape"):
                    break
                cur = cur._input(0)
                if cur is None:
                    return False
            else:
                return False
            unalloc_grads.append(g)
    if unalloc_writes or unalloc_grads:
        unalloc_write_tokens = set()
        for t in unalloc_writes:
            tok = t._saved_storage_version()[1]
            if tok in unalloc_write_tokens:
                return False
            unalloc_write_tokens.add(tok)
        all_write_tokens = set(unalloc_write_tokens)
        for p, m, v, _, _ in entries:
            for t in (p, m, v):
                if t._mem_ptr_now:
                    tok = t._saved_storage_version()[1]
                    if tok in unalloc_write_tokens:
                        return False
                    all_write_tokens.add(tok)
        for g in unalloc_grads:
            if g._saved_storage_version()[1] in all_write_tokens:
                return False
        if unalloc_write_tokens:
            for _, _, _, g, _ in entries:
                if g._mem_ptr_now and g._saved_storage_version()[1] in unalloc_write_tokens:
                    return False
    if len(write_ranges) > 1:
        write_ranges.sort()
        prev_end = write_ranges[0][1]
        for start, end in write_ranges[1:]:
            if start < prev_end:
                return False
            prev_end = end
    if write_ranges and grad_ranges:
        grad_ranges.sort()
        i = 0
        j = 0
        nw = len(write_ranges)
        ng = len(grad_ranges)
        while i < nw and j < ng:
            ws, we = write_ranges[i]
            gs, ge = grad_ranges[j]
            if we <= gs:
                i += 1
            elif ge <= ws:
                j += 1
            else:
                return False
    return True


def _cuda_adam_updates(entries, lr, b0, b1, weight_decay, eps, *, torch_math=False, maximize=False):
    """Couple decay before both moments. Keep the original gradient read-only."""
    from jittor._core.var import device_scope_like

    if not entries:
        return []
    live = isinstance(lr, jt.Var)
    buckets = {}
    get_dtype = _fused_adamw_cuda._NATIVE_DTYPE_GETTER or (lambda x: x.dtype)
    for i, (p, m, v, g, step) in enumerate(entries):
        buckets.setdefault((str(get_dtype(p)), 0 if live else step), []).append(i)
    results = [None] * len(entries)
    with jt.no_grad(), device_scope_like(entries[0][0]):
        for (_, step), indices in buckets.items():
            data = dict(_order_prepared_storage_writes=1, live=int(live),
                        maximize=int(maximize), torch_math=int(torch_math),
                        backend_math=int(jt.flags.cuda_kernel_math == "backend"))
            if not live:
                scalars = _adam_scalars(step + 1, lr, (b0, b1), weight_decay, eps, torch_math)
                data.update(zip(("b0", "b1", "a0", "a1", "wd", "eps", "scale", "correction"), scalars))
            for start in range(0, len(indices), _ADAM_BATCH):
                batch = indices[start:start + _ADAM_BATCH]
                targets = [x for i in batch for x in entries[i][:3]]
                inputs = [entries[i][3] for i in batch]
                # Only pending producers need explicit dependency edges in
                # eager execution. Always retain the full inputs on replay.
                if live or not all(x.is_finished for x in targets):
                    inputs.extend(targets)
                if live:
                    inputs.append(lr)
                # Bind through temporary holders so the regular optimizer
                # writers still own leaf status, versioning and capture.
                outputs = jt.code(inputs, [x._alias() for x in targets],
                                  cuda_header=_ADAM_HEADER, cuda_src=_ADAM_SRC,
                                  data=data, backend="cuda")
                for j, i in enumerate(batch):
                    results[i] = outputs[3*j:3*j+3]
    return results


_cuda_adam_updates.accepts_live_step = True
_cuda_adam_updates.pack_live_adam_hyperparameters = _adam_scalars
register_kernel("optim.adam_fused", "cuda", _cuda_adam_updates, supports=_supports_cuda_adam)


def _try_acl_adam_update(*args, **options):
    from jittor.backends.acl.kernels.ops.adam_update import try_tiled_adam_update
    return try_tiled_adam_update(*args, **options)


register_kernel("optim.adam_update_", "acl", _try_acl_adam_update, dtypes=("bfloat16",))


def apply_adam_update(param, grad, value, momentum, *, lr, eps, weight_decay,
                      betas, step, decoupled_weight_decay=False, torch_math=False,
                      variance_writer=None, parameter_writer=None, scalar_adamw=False):
    """Apply one step, retrying the full expression only on an explicit decline."""
    write_param = parameter_writer or _update_preserve_dtype
    if torch_math:
        kernel = select_kernel("optim.adam_update_", param, grad, value, momentum)
        if kernel is not None:
            applied = kernel(
                param, grad, value, momentum, lr=lr, eps=eps, weight_decay=weight_decay,
                betas=betas, step=step, decoupled_weight_decay=decoupled_weight_decay,
                torch_math=True, variance_writer=variance_writer,
                parameter_writer=write_param)
            if applied is True:
                return
            if applied is not False:
                raise TypeError("an in-place Adam kernel must return True or False")

    updated = adam_update(
        param, grad, value, momentum, lr=lr, eps=eps, weight_decay=weight_decay,
        betas=betas, step=step, decoupled_weight_decay=decoupled_weight_decay,
        torch_math=torch_math, scalar_adamw=scalar_adamw, variance_writer=variance_writer)
    write_param(param, updated)


def _torch_bias_correction(value, correction):
    # Form BF16 scalars through FP32 to avoid narrowing in the constructor.
    dtype = "float32" if dtype_name(value.dtype) == "bfloat16" else value.dtype
    return jt.array(correction, dtype=dtype).cast(value.dtype).stop_grad()


def _dense_cpu_moments(grad, value, momentum, b0, b1, variance_writer=None):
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
    (variance_writer or _update_preserve_dtype)(value, variance)
    return True


def adam_update(param, grad, value, momentum, *, lr, eps, weight_decay,
                betas, step, decoupled_weight_decay=False, torch_math=False,
                scalar_adamw=False, variance_writer=None):
    """Shared Adam arithmetic; callers own gradient sourcing and step counters.

    Native Adam historically puts epsilon before bias scaling. Torch and
    AdamW put it after scaling; keep that policy explicit at the call site.
    """
    write_variance = variance_writer or _update_preserve_dtype
    b0, b1 = betas
    backend = dispatch_context(param).backend if torch_math else None
    stable_state = backend == "cpu"
    if weight_decay != 0 and decoupled_weight_decay:
        param = (param * (1 - lr * weight_decay)).cast(param.dtype)
        if stable_state and dtype_name(param.dtype) == "float32":
            # Torch rounds the in-place decay before addcdiv_. Keep the CPU
            # compiler from contracting the multiply and final subtraction.
            param.stop_fuse()
    elif weight_decay != 0 or not torch_math and not decoupled_weight_decay:
        grad = grad + param * weight_decay
    is_complex = dtype_name(grad.dtype).startswith("complex")
    cuda_scalar = (scalar_adamw and backend == "cuda" and dtype_name(param.dtype) == "float32"
                   and grad.dtype == momentum.dtype == value.dtype == param.dtype
                   and grad.shape == momentum.shape == value.shape == param.shape
                   and isinstance(b0, (float, int)) and isinstance(b1, (float, int)))
    if cuda_scalar:
        # Reuse the CUDA Adam overlap check for allocated and pending views.
        if _supports_cuda_adam([(param, momentum, value, grad, step)]):
            mean, variance = _fused_adamw_cuda.scalar_moments(grad, momentum, value, b0, b1)
            _update_preserve_dtype(momentum, mean)
        else:
            mean, = _fused_adamw_cuda.scalar_moments(grad, momentum, None, b0, b1)
            _update_preserve_dtype(momentum, mean)
            variance, = _fused_adamw_cuda.scalar_moments(grad, None, value, b0, b1)
        write_variance(value, variance)
    elif is_complex and torch_math:
        # PyTorch updates complex parameters via componentwise real/imag second moments.
        grad_sq = (grad.real * grad.real + jt.unary(grad.imag * grad.imag, "as_imag")).cast(value.dtype)
    elif is_complex:
        grad_sq = (grad.real * grad.real + grad.imag * grad.imag).cast(value.dtype)
    else:
        grad_sq = grad * grad
    if stable_state:
        # Checkpointed states and a live state's views can give the CPU fuser
        # different intermediate outputs. Prevent contraction across the state
        # summands, so identical gradients/state round alike in both graphs.
        # These are lazy materialization boundaries, not a graph-wide sync.
        grad.stop_fuse()
        if not _dense_cpu_moments(grad, value, momentum, b0, b1, write_variance):
            old_m = (b0 * momentum).stop_fuse()
            new_m = ((1 - b0) * grad).stop_fuse()
            old_v = (b1 * value).stop_fuse()
            new_v = ((1 - b1) * grad_sq).stop_fuse()
            _update_preserve_dtype(momentum, old_m + new_m)
            write_variance(value, old_v + new_v)
        momentum.stop_fuse()
        value.stop_fuse()
    elif not cuda_scalar:
        _update_preserve_dtype(momentum, b0 * momentum + (1 - b0) * grad)
        write_variance(value, b1 * value + (1 - b1) * grad_sq)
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
        if (scalar_adamw and backend == "cuda"
                and dtype_name(v_for_sqrt.dtype) == "float32"
                and isinstance(correction, float)):
            # CUDA Tensor / Python scalar rounds the reciprocal to FP32,
            # whereas foreach divides by the rounded correction itself.
            inv_correction = 1.0 / correction
            if cuda_scalar and isinstance(lr, (int, float)) and isinstance(eps, (int, float)):
                scale = -lr / (1 - b0 ** float(step))
                return _fused_adamw_cuda.scalar_addcdiv(param, momentum, value, inv_correction, eps, scale)
            denom = jt.sqrt(v_for_sqrt) * inv_correction + eps
        else:
            scalar = _torch_bias_correction(v_for_sqrt, correction) if torch_math else correction
            denom = jt.sqrt(v_for_sqrt) / scalar + eps
        if backend == "cuda" and dtype_name(param.dtype) == "float16":
            # CUDA addcdiv computes the scaled quotient in opmath precision.
            # Rounding the numerator to half first can erase the entire step.
            scale = lr / (1 - b0 ** float(step))
            delta = momentum.cast("float32") * scale / denom.cast("float32")
            return (param.cast("float32") - delta).cast(param.dtype)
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

    Dense CUDA groups use the multi-tensor update by default. Set
    ``fused=False`` on the optimizer or a parameter group to opt out.

    Example::

        optimizer = nn.Adam(model.parameters(), lr, eps=1e-8, betas=(0.9, 0.999))
        optimizer.step(loss)
    """
    def __init__(self, params, lr, eps=1e-8, betas=(0.9, 0.999), weight_decay=0, fused=None):
        super().__init__(params, lr)
        self.fused = fused
        self.eps = eps
        self.betas = betas
        self.weight_decay = weight_decay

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
            indices = [
                i for i, (p, g) in enumerate(zip(pg["params"], grads))
                if _param_requires_grad(p) and _grad_matches_param(p, g) and id(p) not in absent
            ]
            if (indices and pg.get("fused", self.fused) is not False
                    and all(isinstance(x, (int, float)) for x in (lr, eps, b0, b1, weight_decay))
                    and dispatch_context(pg["params"][indices[0]]).backend == "cuda"):
                active = [(pg["params"][i], pg["m"][i], pg["values"][i], grads[i], param_steps[i])
                          for i in indices]
                if _all_same_gpu_device(active) and _native_adamw_writers_intact(active):
                    provider = select_kernel("optim.adam_fused", active)
                    if provider is not None:
                        updates = provider(active, lr, b0, b1, weight_decay, eps)
                        targets = [x for row in active for x in row[:3]]
                        values = [x for triple in updates for x in triple]
                        _update_many_preserve_dtype(targets, values)
                        for i in indices:
                            param_steps[i] += 1
                            if pg["params"][i].is_stop_grad():
                                pg["params"][i].start_grad()
                        continue
            for i in indices:
                p, g, v, m = pg["params"][i], grads[i], pg["values"][i], pg["m"][i]
                param_steps[i] += 1
                _update_preserve_dtype(p, adam_update(
                    p, g, v, m, lr=lr, eps=eps, weight_decay=weight_decay,
                    betas=(b0, b1), step=float(param_steps[i])))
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
                        or (
                            getattr(candidate, "accepts_live_hyperparameters", False)
                            and _is_live_adam_header(lr)
                        )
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
                _update_preserve_dtype(p, adam_update(
                    p, g, v, m, lr=lr, eps=eps, weight_decay=weight_decay,
                    betas=(b0, b1), step=float(param_steps[i]),
                    decoupled_weight_decay=True))
        self.post_step()
