"""Stable Torch autograd owners over the native Var/Op differentiation graph.

Installation publishes these objects. Native delegates belong to InstallContext;
Function input/output bookkeeping belongs to each native one-shot call context.
"""
import contextlib
from contextvars import ContextVar
from typing import Callable, Deque, Optional
import threading
from collections import deque
import jittor as jt
import numpy as np
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from .context import get_install_context
from ._placeholder_context import _PlaceholderContext
from . import profiler as _profiler
from ..diagnostics import EXPECTED, swallowed


# Keep the Torch create_graph mode visible to custom Function backward calls.
# Native jt.grad behavior remains unchanged outside a Torch autograd call.
_backward_create_graph: ContextVar[Optional[bool]] = ContextVar("torch_backward_create_graph", default=None)


@contextlib.contextmanager
def _create_graph_scope(create_graph):
    token = _backward_create_graph.set(bool(create_graph))
    try:
        yield
    finally:
        _backward_create_graph.reset(token)


def _state():
    return get_install_context(jt).state["autograd_api"]


def snapshot_saved_storage_version(tensor):
    """Capture a saved-tensor version tuple, resolving provisional dynamic
    shapes or deferred storage layouts first so later materialization cannot
    trigger a false in-place modification error during backward()."""
    if not isinstance(tensor, jt.Var):
        return None
    tensor._resolve_dynamic_layout_if_needed()
    return tuple(tensor._saved_storage_version())


def save_for_backward(self, *tensors):
    # Forward receives native input tapes. Saving a direct input must retain
    # the caller's gradient edge so a differentiable backward can reach it.
    origins = getattr(self, "_torch_saved_input_origins", {})
    self._saved_tensors = tuple(origins.get(id(t), t) for t in tensors)
    # Keep the existing holder-rebinding guard on the tensors actually saved.
    # Forward intermediates retain their own identity and history.
    self._saved_versions = tuple(
        snapshot_saved_storage_version(t) for t in self._saved_tensors)


def save_for_forward(self, *tensors):
    """Save tensors for forward-mode AD (``jvp``) on the Function context."""
    self._saved_for_forward = tuple(tensors)


def mark_non_differentiable(self, *args):
    """Mark output tensors as non-differentiable without mutating caller tensors."""
    existing = getattr(self, "_non_differentiable", ())
    self._non_differentiable = existing + tuple(args)


def _saved_tensors(self):
    saved = getattr(self, "_saved_tensors", ())
    versions = getattr(self, "_saved_versions", None)
    if versions:
        for tensor, version in zip(saved, versions):
            if isinstance(tensor, jt.Var) and version is not None \
                    and tuple(tensor._saved_storage_version()) != version:
                raise RuntimeError(
                    "one of the variables needed for gradient "
                    "computation has been modified by an inplace "
                    "operation")
    return saved


def _sum_grad_to(grad, shape):
    if grad is None or shape is None or not isinstance(grad, jt.Var):
        return grad
    gshape = grad.shape
    if list(gshape) == list(shape):
        return grad
    tgt_items = 1
    for s in shape: tgt_items *= int(s)
    g_items = 1
    for s in gshape: g_items *= int(s)
    if tgt_items == 0 or (tgt_items != g_items and g_items % max(tgt_items, 1) != 0):
        import warnings as _warnings
        _warnings.warn(
            "a custom autograd Function returned a gradient of shape %s for an input of shape %s; "
            "the element counts (%d vs %d) are not broadcast-compatible, so a zero gradient is used "
            "for that input. Check the backward's return order." % (tuple(gshape), tuple(shape), g_items, tgt_items),
            RuntimeWarning, stacklevel=3)
        return jt.zeros([int(s) for s in shape], dtype=grad.dtype)
    # drop leading dims that the input doesn't have (broadcast prepended them)
    extra = len(gshape) - len(shape)
    if extra > 0:
        grad = grad.sum(dims=tuple(range(extra)))
        gshape = grad.shape
    # sum over dims where the input was size-1 but grad is larger (keepdim)
    reduce_dims = [i for i in range(len(shape))
                   if int(shape[i]) == 1 and int(gshape[i]) != 1]
    if reduce_dims:
        grad = grad.sum(dims=tuple(reduce_dims), keepdims=True)
    if list(grad.shape) != list(shape):
        grad = grad.reshape(tuple(int(s) for s in shape))
    return grad


def _ensure_diff_function_outputs(ctx, result):
    non_diff_slots = ctx.__dict__.get("_non_differentiable_slots")
    if isinstance(result, jt.Var):
        if ((not non_diff_slots or 0 not in non_diff_slots)
                and _jittor_dtype_name(result.dtype).startswith(("float", "bfloat", "complex"))):
            result.start_grad()
        return
    if isinstance(result, (tuple, list)):
        for i, value in enumerate(result):
            if (isinstance(value, jt.Var)
                    and (not non_diff_slots or i not in non_diff_slots)
                    and _jittor_dtype_name(value.dtype).startswith(("float", "bfloat", "complex"))):
                value.start_grad()


_ACTIVE_FUNCTION_TLS = threading.local()
_GRAPH_CAP_ACTIVE = getattr(jt.core, "graph_capture_active", None)
_STATE_CAP_ACTIVE = getattr(jt.core, "_state_capture_active", None)
_GRAD_OPTIONAL_PREPARE = getattr(jt.core, "_grad_optional_prepare", None)
_IS_COMPLEX_DTYPE_CACHE = {}
_NANO_STRING_TYPE = type(jt.core.NanoString("float32"))


def _detach_stopped(out, slots=None):
    _Var = jt.Var
    if isinstance(out, _Var):
        if (slots is None and out.requires_grad) or (slots is not None and 0 in slots):
            v = out.detach(); v.stop_grad(); return v
        return out
    if isinstance(out, (tuple, list)):
        fixed = None
        for i in (range(len(out)) if slots is None else slots):
            if i < len(out) and isinstance(out[i], _Var) and (slots is not None or out[i].requires_grad):
                if fixed is None: fixed = list(out)
                dv = out[i].detach(); dv.stop_grad(); fixed[i] = dv
        return type(out)(fixed) if fixed is not None else out
    return out


def _call_record_inputs(self, *args, **kw):
    cls = type(self)
    if getattr(cls, "backward", None) is None:
        return _state()["native_function_call"](self, *args, **kw)
    if kw:
        raise TypeError("apply() takes no keyword arguments")
    ctx = self._new_call_context()
    _Var = jt.Var
    no_grad_now, any_grad = bool(jt.flags.no_grad), False
    try:
        needs_l = []
        for v in args:
            rg = bool(v.requires_grad) if isinstance(v, _Var) else False
            needs_l.append(rg)
            if rg: any_grad = True
        ctx.needs_input_grad = tuple(needs_l)
        ctx._fwd_input_shapes = [(tuple(v.shape) if isinstance(v, _Var) else None) for v in args] if (any_grad and not no_grad_now) else None
    except EXPECTED as exc:
        swallowed("torch/installers/autograd.py _call_record_inputs: input metadata", exc)
        ctx._fwd_input_shapes = None
        try: ctx.needs_input_grad = tuple(bool(isinstance(v, _Var) and v.requires_grad) for v in args)
        except EXPECTED as exc3:
            swallowed("torch/installers/autograd.py _call_record_inputs: ctx.needs_input_grad = tuple(", exc3)
            ctx.needs_input_grad = tuple(isinstance(v, _Var) for v in args)
        any_grad = any(ctx.needs_input_grad)
    if no_grad_now or not any_grad:
        out = ctx.execute(*args)
        non_diff_slots = ctx.__dict__.get("_non_differentiable_slots")
        return _detach_stopped(out, non_diff_slots) if non_diff_slots else (out if no_grad_now else _detach_stopped(out))
    ctx._torch_caller_inputs = args
    try:
        out = ctx._run_call_impl(args, kw, _ensure_diff_function_outputs)
    finally:
        ctx.__dict__.pop("_torch_caller_inputs", None)
    ctx_dict = ctx.__dict__
    rebinds = ctx_dict.get("_taped_input_rebinds")
    if rebinds:
        versions = ctx_dict.get("_saved_versions")
        if versions:
            ctx._saved_versions = tuple((rebinds.get(v[0], v[0]), *v[1:]) if v is not None else None for v in versions)
    non_diff_slots = ctx_dict.get("_non_differentiable_slots")
    if non_diff_slots:
        out = _detach_stopped(out, non_diff_slots)
    try:
        outs = (out,) if isinstance(out, _Var) else (out if isinstance(out, (tuple, list)) else (out,))
        ctx._fwd_outputs = [(tuple(o.shape), o.dtype, int(o.placement_backend), int(o.device_id), type(o)) if isinstance(o, _Var) else None for o in outs]
    except EXPECTED as exc:
        swallowed("torch/installers/autograd.py _call_record_inputs: outs = out if isinstance(out, (tuple, list)) else (out,)", exc)
        ctx._fwd_outputs = None
    return out


def set_materialize_grads(self, value):
    self._materialize_grads = bool(value)


def function_grad(self, *grad_outputs):
    bw = getattr(type(self), "backward", None)
    if bw is None:
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute 'grad'")
    # materialize_grads (torch default True): jittor hands None for a taped
    # output that doesn't reach the backward'd scalar, whereas PyTorch passes
    # zeros_like(output) for every Tensor output slot (including non-differentiable
    # int/bool outputs) unless set_materialize_grads(False) was called.
    if getattr(self, "_materialize_grads", True) and any(
            g is None for g in grad_outputs):
        outs = getattr(self, "_fwd_outputs", None)
        if outs is not None:
            from .frontend import tensor_frontend
            go = list(grad_outputs)
            for i in range(min(len(go), len(outs))):
                if go[i] is None and outs[i] is not None:
                    shp, raw_dt, pb, dev_id, otype = outs[i]
                    dt = _jittor_dtype_name(raw_dt)
                    dev = ("cpu" if pb == 0 else (f"cuda:{dev_id}" if dev_id >= 0 else "cuda") if pb in (1, 3, 4) else (("cuda" if jt.flags.use_cuda else "cpu") if pb == -1 else None))
                    if dev is not None:
                        with tensor_frontend(otype, device=dev):
                            go[i] = jt.zeros(shp, dtype=dt)
                    else:
                        go[i] = jt.zeros(shp, dtype=dt)
            grad_outputs = tuple(go)
    requested = _backward_create_graph.get()
    grad_scope = (contextlib.nullcontext() if requested is None else
                  (jt.enable_grad() if requested else jt.no_grad()))
    with grad_scope:
        ret = bw(self, *grad_outputs)
    shapes = getattr(self, "_fwd_input_shapes", None)
    if shapes is None:
        return ret
    single = not isinstance(ret, (tuple, list))
    grads = [ret] if single else list(ret)
    # backward may include unused slots for optional forward arguments
    # omitted at apply(). Only trailing None values may be discarded.
    if len(grads) > len(shapes):
        if any(g is not None for g in grads[len(shapes):]):
            raise RuntimeError(
                f"{type(self).__name__} returned an incorrect number of gradients "
                f"(expected {len(shapes)}, got {len(grads)})")
        del grads[len(shapes):]
    # reduce each input-grad to its forward input shape (torch broadcast bwd)
    for i in range(min(len(grads), len(shapes))):
        grads[i] = _sum_grad_to(grads[i], shapes[i])
    return grads[0] if single else tuple(grads)


def _as_list(x):
    if isinstance(x, jt.Var):
        return [x]
    return list(x)


def _is_complex_var(var):
    if not isinstance(var, jt.Var): return False
    dt = var.dtype
    if type(dt) is _NANO_STRING_TYPE: return str(dt).startswith("complex")
    try: res = _IS_COMPLEX_DTYPE_CACHE.get(dt)
    except TypeError: return _jittor_dtype_name(dt).startswith("complex")
    if res is None:
        res = _jittor_dtype_name(dt).startswith("complex")
        if len(_IS_COMPLEX_DTYPE_CACHE) < 64: _IS_COMPLEX_DTYPE_CACHE[dt] = res
    return res


class _VJPSeed(jt.Function):
    """Form the real VJP inner product without differentiating ``seed`` in this pass."""

    def execute(self, out, seed):
        self._seed = seed
        if _is_complex_var(out):
            return (out * seed.conj()).real.sum()
        return (out * seed).sum()

    def grad(self, grad_out):
        return grad_out * self._seed, None


class _VJPSeedDirect(jt.Function):
    def execute(self, out):
        pb = out.placement_backend
        if pb == 0 and jt.flags.use_cuda:
            with jt.flag_scope(use_cuda=0): return jt.core.ops.array(0.0).cpu()
        z = jt.core.ops.array(0.0)
        return z.to_device(out.device_id) if (pb > 0 and out.device_id >= 0 and out.device_id != jt.flags.device_id) else z
    def grad(self, grad_out): return self._seed


def _materialized_zero_like(inp, create_graph):
    torch_ns = get_install_context(jt).target_namespace
    zero = torch_ns.zeros(tuple(inp.shape), dtype=inp.dtype, device=inp.device)
    if create_graph:
        zero.start_grad()
    else:
        zero.stop_grad()
    return zero


def _vjp_term(out, weight, *, create_graph, allow_non_scalar_none=False):
    out_complex = _is_complex_var(out)
    if weight is None:
        if not allow_non_scalar_none and isinstance(out, jt.Var) and out.numel() != 1:
            raise RuntimeError(
                "grad can be implicitly created only for scalar outputs "
                "(got output shape(s) %s); pass grad_outputs="
                % str(tuple(out.shape)))
        if out_complex:
            raise RuntimeError(
                "grad can be implicitly created only for real scalar outputs, "
                "got %s" % out.dtype)
        return out.sum()
    if not isinstance(weight, jt.Var):
        raise TypeError(
            "grad_outputs must contain Tensors or None, got %s"
            % type(weight).__name__)
    w_complex = _is_complex_var(weight)
    if out_complex and not w_complex:
        raise RuntimeError(
            "Expected complex grad_output for complex output, got %s" % weight.dtype)
    if not out_complex and w_complex:
        raise RuntimeError(
            "Expected real grad_output for real output, got %s" % weight.dtype)
    w = weight
    if tuple(w.shape) != tuple(out.shape):
        raise RuntimeError(
            "Mismatch in shape: grad_output[0] has a shape of %s and "
            "output[0] has a shape of %s." % (tuple(w.shape), tuple(out.shape)))
    if w.dtype != out.dtype:
        w = w.cast(out.dtype)
    if create_graph and getattr(w, "requires_grad", False):
        return _VJPSeed()(out, w)
    if not create_graph and not out_complex:
        out_pb, w_pb = int(out.placement_backend), int(w.placement_backend)
        cur_dev = int(jt.flags.device_id) if jt.flags.use_cuda else -1
        out_eff = (0, -1) if (out_pb == 0 or (out_pb < 0 and not jt.flags.use_cuda)) else (out_pb if out_pb > 0 else 1, int(out.device_id) if int(out.device_id) >= 0 else cur_dev)
        w_eff = (0, -1) if (w_pb == 0 or (w_pb < 0 and not jt.flags.use_cuda)) else (w_pb if w_pb > 0 else 1, int(w.device_id) if int(w.device_id) >= 0 else cur_dev)
        if out_eff != w_eff:
            raise RuntimeError("Expected all tensors to be on the same device, but grad_outputs and outputs are on different devices")
        w_det = w.detach() if (getattr(w, "requires_grad", False) or w._has_gradient_edge()) else w
        if w_det is not w: w_det.stop_grad()
        fn = _VJPSeedDirect(); fn._seed = w_det
        return fn(out)
    w_det = w.detach()
    w_det.stop_grad()
    if out_complex:
        return (out * w_det.conj()).real.sum()
    return (out * w_det).sum()


def _build_vjp_loss(outs, gos, *, create_graph, allow_non_scalar_none=False):
    if gos is None:
        terms = [
            _vjp_term(o, None, create_graph=create_graph,
                      allow_non_scalar_none=allow_non_scalar_none)
            for o in outs
        ]
    else:
        if len(gos) != len(outs):
            raise RuntimeError(
                "got %d grad_outputs for %d outputs" % (len(gos), len(outs)))
        terms = [
            _vjp_term(o, w, create_graph=create_graph,
                      allow_non_scalar_none=allow_non_scalar_none)
            for o, w in zip(outs, gos)
        ]
    loss = terms[0]
    for term in terms[1:]:
        loss = loss + term
    return loss


_ACTIVE_GRAD_TARGETS_TLS = __import__("threading").local()


def _active_grad_target_ids():
    stack = getattr(_ACTIVE_GRAD_TARGETS_TLS, "stack", None)
    if not stack:
        return ()
    return stack[-1]


def is_active_grad_target(var_id):
    stack = getattr(_ACTIVE_GRAD_TARGETS_TLS, "stack", None)
    if not stack:
        return False
    for ids in stack:
        if var_id in ids:
            return True
    return False


def grad(outputs, inputs, grad_outputs=None, retain_graph=None,
         create_graph=False, only_inputs=True, allow_unused=None,
         is_grads_batched=False, materialize_grads=False):
    # torch.autograd.grad(outputs, inputs, ...) -> tuple of grads, one per
    # input. jittor's jt.grad takes a single scalar loss; when several
    # outputs (or grad_outputs weights) are given, reduce them to one scalar
    # via sum(grad_outputs * output), matching torch's vector-Jacobian product.
    outs = _as_list(outputs)
    ins = _as_list(inputs)
    if any(not o._has_gradient_edge() for o in outs):
        raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
    for inp in ins:
        if not isinstance(inp, jt.Var) or not getattr(inp, "requires_grad", False):
            raise RuntimeError("One of the differentiated Tensors does not require grad")
    # torch keeps these two separate: retain_graph decides whether the graph
    # survives the call, create_graph decides whether the RETURNED grads are
    # themselves differentiable. Folding create_graph into retain_graph made
    # create_graph=False still hand back differentiable tensors.
    rg = bool(create_graph) if retain_graph is None else bool(retain_graph)
    if materialize_grads and allow_unused is False:
        raise ValueError(
            "Expected allow_unused to be True or not passed when "
            "materialize_grads=True, but got: allow_unused=False.")
    allow_unused = bool(materialize_grads) if allow_unused is None \
        else bool(allow_unused)
    if is_grads_batched:
        if grad_outputs is None:
            raise RuntimeError(
                "grad_outputs must be provided when is_grads_batched=True")
        batched_gos = _as_list(grad_outputs)
        if len(batched_gos) != len(outs):
            raise RuntimeError(
                "got %d grad_outputs for %d outputs" % (len(batched_gos), len(outs)))
        batch_size = None
        norm_gos = []
        for o, w in zip(outs, batched_gos):
            if w is None:
                raise RuntimeError(
                    "grad_outputs cannot contain None when is_grads_batched=True")
            if not isinstance(w, jt.Var):
                raise TypeError(
                    "grad_outputs must contain Tensors when is_grads_batched=True, got %s"
                    % type(w).__name__)
            w_var = w
            if w_var.ndim < 1 or tuple(w_var.shape[1:]) != tuple(o.shape):
                raise RuntimeError(
                    "Mismatch in batched grad_output shape %s for output shape %s"
                    % (tuple(w_var.shape), tuple(o.shape)))
            if batch_size is None:
                batch_size = int(w_var.shape[0])
            elif int(w_var.shape[0]) != batch_size:
                raise RuntimeError(
                    "All batched grad_outputs must share the same batch size")
            norm_gos.append(w_var)
        per_batch = []
        for idx in range(batch_size):
            slice_gos = [w[idx] for w in norm_gos]
            per_batch.append(grad(
                outs, ins, grad_outputs=slice_gos,
                retain_graph=(True if idx + 1 < batch_size else rg),
                create_graph=create_graph, only_inputs=only_inputs,
                allow_unused=True, is_grads_batched=False,
                materialize_grads=False))
        torch_ns = get_install_context(jt).target_namespace
        stacked = []
        for inp_idx, inp in enumerate(ins):
            items = [row[inp_idx] for row in per_batch]
            if batch_size == 0:
                empty = torch_ns.zeros((0,) + tuple(inp.shape), dtype=inp.dtype, device=inp.device)
                if create_graph:
                    empty.start_grad()
                else:
                    empty.stop_grad()
                stacked.append(empty)
            elif all(item is None for item in items):
                if materialize_grads:
                    stacked.append(_materialized_zero_like(inp, create_graph))
                elif not allow_unused:
                    raise RuntimeError(
                        "One of the differentiated Tensors appears to not have been "
                        "used in the graph. Set allow_unused=True if this is desired.")
                else:
                    stacked.append(None)
            else:
                filled = [
                    _materialized_zero_like(inp, create_graph) if item is None else item
                    for item in items
                ]
                s = torch_ns.stack(filled, dim=0)
                if not create_graph:
                    s = s.detach()
                    s.stop_grad()
                stacked.append(s)
        return tuple(stacked)
    gos = None if grad_outputs is None else _as_list(grad_outputs)
    cg, prepared = bool(create_graph), False
    eg_cm = jt.enable_grad() if jt.flags.no_grad else None
    if eg_cm is not None: eg_cm.__enter__()
    try:
        loss = _build_vjp_loss(outs, gos, create_graph=cg, allow_non_scalar_none=False)
        _stack = getattr(_ACTIVE_GRAD_TARGETS_TLS, "stack", None)
        if _stack is None: _stack = _ACTIVE_GRAD_TARGETS_TLS.stack = []
        cb_stack = getattr(_callback_tasks, "stack", None)
        if cb_stack is None: cb_stack = _callback_tasks.stack = []
        callbacks = deque()
        _stack.append({t.id for t in ins}); cb_stack.append(callbacks)
        cg_tok = _backward_create_graph.set(cg)
        try:
            if _GRAD_OPTIONAL_PREPARE is not None and not cg:
                gs, prepared = _GRAD_OPTIONAL_PREPARE(loss, ins, rg, False)
            else:
                gs = jt.core.grad_optional(loss, ins, rg)
            while callbacks: callbacks.popleft()()
        finally:
            _backward_create_graph.reset(cg_tok); cb_stack.pop(); callbacks.clear(); _stack.pop()
    finally:
        if eg_cm is not None: eg_cm.__exit__(None, None, None)
    if any(g is None for g in gs):
        gs = list(gs)
        if materialize_grads:
            for i, value in enumerate(gs):
                if value is None: gs[i] = _materialized_zero_like(ins[i], cg)
        elif not allow_unused:
            raise RuntimeError("One of the differentiated Tensors appears to not have been used in the graph. Set allow_unused=True if this is desired.")
    if prepared: return tuple(gs)
    gs = [g.cast(ins[i].dtype) if (g is not None and g.dtype != ins[i].dtype) else g for i, g in enumerate(gs)]
    if not cg:
        for i, g in enumerate(gs):
            if isinstance(g, jt.Var):
                g = g.detach(); g.stop_grad(); gs[i] = g
    return tuple(gs)


from .grad import (  # noqa: E402, F401
    _gradcheck_evaluate,
    _gradcheck_numpy,
    _gradcheck_outputs,
    _gradcheck_perturbed,
    _gradcheck_var,
    gradcheck,
)


def backward(tensors, grad_tensors=None, retain_graph=None,
             create_graph=False, inputs=None):
    # torch.autograd.backward(tensors, ...) accumulates grads into leaf
    # .grad in a single backward traversal so hooks fire once and
    # retain_graph=False can differentiate multiple roots together.
    ts = _as_list(tensors)
    if not ts:
        return None
    gts = None if grad_tensors is None else _as_list(grad_tensors)
    if gts is not None and len(gts) != len(ts):
        raise RuntimeError(
            "got %d grad_tensors for %d tensors" % (len(gts), len(ts)))
    if len(ts) == 1:
        gt = None if gts is None else gts[0]
        ts[0].backward(gradient=gt, retain_graph=retain_graph,
                       create_graph=create_graph, inputs=inputs)
        return None
    if any(not t.requires_grad or not t._has_gradient_edge() for t in ts):
        raise RuntimeError(
            "element 0 of tensors does not require grad and does not have a grad_fn")
    with jt.enable_grad():
        loss = _build_vjp_loss(ts, gts, create_graph=bool(create_graph),
                               allow_non_scalar_none=False)
    loss.backward(retain_graph=retain_graph, create_graph=create_graph,
                  inputs=inputs)
    return None


class EventList(_profiler.EventList):
    """``torch.autograd.profiler`` result list; see ``compat/torch/profiler.py``."""


class profile(_profiler.profile):
    """``torch.autograd.profiler.profile`` on :func:`jittor.profiling.profile`."""

    _event_list = EventList

    def __init__(self, enabled=True, *, use_cuda=False, use_device=None, record_shapes=False,
                 with_flops=False, profile_memory=False, with_stack=False, with_modules=False,
                 use_kineto=False, use_cpu=True, experimental_config=None, **_ignored):
        activities = {_profiler.ProfilerActivity.CPU}
        if use_cuda or use_device == "cuda":
            activities.add(_profiler.ProfilerActivity.CUDA)
        super().__init__(activities=activities, record_shapes=record_shapes,
                         profile_memory=profile_memory, with_stack=with_stack,
                         with_flops=with_flops, enabled=enabled)

    @property
    def function_events(self):
        return self.events()

    @property
    def self_cpu_time_total(self):
        return sum(e.self_cpu_time_total for e in self.events())

    def table(self, sort_by=None, row_limit=100, **kwargs):
        return self.key_averages().table(sort_by=sort_by, row_limit=row_limit, **kwargs)


class saved_tensors_hooks:
    def __init__(self, pack_hook=None, unpack_hook=None):
        self.pack_hook = pack_hook
        self.unpack_hook = unpack_hook

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class save_on_cpu(saved_tensors_hooks):
    def __init__(self, pin_memory=False, device_type="cuda"):
        super().__init__(None, None)


def _normalize_index(idx):
    if isinstance(idx, jt.Var):
        cpu = getattr(idx.detach(), "cpu")
        arr = np.asarray(cpu().numpy())
        if arr.ndim == 0:
            return bool(arr.item()) if arr.dtype == np.bool_ else int(arr.item())
        if arr.dtype == np.bool_:
            return [int(i) for i in np.flatnonzero(arr)]
        return [int(x) for x in arr.reshape(-1)]
    if isinstance(idx, tuple):
        return tuple(_normalize_index(i) for i in idx)
    if isinstance(idx, list):
        return [_normalize_index(i) for i in idx]
    return idx


class Function(jt.Function):
    """Torch-style callbacks with native per-call tape and context ownership."""

    def execute(self, *args, **kwargs):
        cls = type(self)
        callers = self.__dict__.pop("_torch_caller_inputs", ())
        _Var = jt.Var
        if callers:
            self._torch_saved_input_origins = {id(t): c for t, c in zip(args, callers) if isinstance(t, _Var) and isinstance(c, _Var)}
            uses_triton = getattr(cls, "_jt_uses_triton", False)
            if uses_triton and not jt.flags.keep_graph and not (_GRAPH_CAP_ACTIVE and _GRAPH_CAP_ACTIVE()) and not (_STATE_CAP_ACTIVE and _STATE_CAP_ACTIVE()):
                ready = [t for t, c in zip(args, callers) if isinstance(t, _Var) and isinstance(c, _Var) and t is not c and not t.is_finished and c.is_finished and t._producer_name() == "tape"]
                if ready: jt.sync(ready, False, False)
            prev_cls = None if uses_triton else getattr(_ACTIVE_FUNCTION_TLS, "cls", None)
            if not uses_triton: _ACTIVE_FUNCTION_TLS.cls = cls
        else:
            uses_triton, prev_cls = True, None
        try:
            # Only the custom backward edge is recorded. Input requires_grad
            # metadata remains available to kernels preparing backward buffers.
            with jt.no_grad():
                setup_context = getattr(cls, "setup_context", None)
                if setup_context is not None:
                    result = cls.forward(*args, **kwargs)
                    setup_context(self, args, result)
                else:
                    result = cls.forward(self, *args, **kwargs)
            non_diff = getattr(self, "_non_differentiable", ())
            if non_diff:
                non_diff_ids = {id(v) for v in non_diff if isinstance(v, jt.Var)}
                values = result if isinstance(result, (tuple, list)) else (result,)
                slots = {
                    i for i, v in enumerate(values)
                    if isinstance(v, jt.Var) and id(v) in non_diff_ids
                }
                self._non_differentiable_slots = slots
                # Detach marked output slots before returning to Function._run_call so
                # tape_together never mutates an external/aliased tensor's stop_grad bit.
                if slots:
                    if isinstance(result, (tuple, list)):
                        out_list = list(result)
                        for i in slots:
                            out_list[i] = out_list[i].detach()
                        result = type(result)(out_list)
                    elif 0 in slots and isinstance(result, jt.Var):
                        result = result.detach()
            return result
        finally:
            if not uses_triton:
                _ACTIVE_FUNCTION_TLS.cls = prev_cls
            # Retain only explicitly saved tensors, not every call argument.
            self.__dict__.pop("_torch_saved_input_origins", None)
            self.__dict__.pop("_non_differentiable", None)

    __call__ = _call_record_inputs
    save_for_backward = save_for_backward
    save_for_forward = save_for_forward
    mark_non_differentiable = mark_non_differentiable
    saved_tensors = property(_saved_tensors)
    set_materialize_grads = set_materialize_grads
    grad = function_grad


class FunctionCtx:
    save_for_backward = save_for_backward
    save_for_forward = save_for_forward
    mark_non_differentiable = mark_non_differentiable
    saved_tensors = property(_saved_tensors)
    set_materialize_grads = set_materialize_grads


class Node:
    """Metadata placeholder; native connectivity is exposed by Tensor.grad_fn."""


def once_differentiable(function):
    return function


def set_detect_anomaly(*args, **kwargs):
    return contextlib.nullcontext()


def detect_anomaly(*args, **kwargs):
    return contextlib.nullcontext()


class record_function(_profiler.record_function):
    """``torch.autograd.profiler.record_function``: a named range in the trace."""


def emit_nvtx(*args, **kwargs):
    return _PlaceholderContext()


def kineto_available():
    return False


_is_profiler_enabled = _profiler._is_profiler_enabled


_callback_tasks = threading.local()


@contextlib.contextmanager
def _backward_callbacks():
    """Drain successful graph-task callbacks after gradients are published."""
    stack = getattr(_callback_tasks, "stack", None)
    if stack is None:
        stack = _callback_tasks.stack = []
    callbacks: Deque[Callable[[], None]] = deque()
    stack.append(callbacks)
    try:
        yield
        while callbacks:
            callbacks.popleft()()
    finally:
        stack.pop()
        callbacks.clear()


class _Engine:
    @staticmethod
    def queue_callback(callback):
        stack = getattr(_callback_tasks, "stack", ())
        if not stack:
            raise RuntimeError("Final callbacks can only be installed during backward pass.")
        if not callable(callback):
            raise TypeError("backward callback must be callable")
        stack[-1].append(callback)


class Variable:
    _execution_engine = _Engine()


def _tensordict_getitem(self, index):
    return _state()["tensordict_getitem"](self, _normalize_index(index))


def _lazy_tensordict_getitem(self, index):
    return _state()["lazy_tensordict_getitem"](self, _normalize_index(index))
