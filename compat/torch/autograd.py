"""Stable Torch autograd owners over the native Var/Op differentiation graph.

Installation publishes these objects. Native delegates belong to InstallContext;
Function input/output bookkeeping belongs to each native one-shot call context.
"""
import contextlib
from typing import Callable, Deque, Optional
import threading
from collections import deque
import jittor as jt
import numpy as np
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.hooks import _backward_grad_mode as _backward_create_graph, _tensor_hook_runner
from jittor._runtime import step_capture as _step_capture
from .context import get_install_context
from ._grad_hooks import _GradHookResults, _combine_vjp_terms, _is_meta_var, _merge_saved_rebinds, _rebind_save_for_backward_tensors
from ._placeholder_context import _PlaceholderContext
from . import profiler as _profiler
from ..diagnostics import EXPECTED, swallowed


@contextlib.contextmanager
def _create_graph_scope(create_graph, hook_runner=None):
    token = _backward_create_graph.set(bool(create_graph))
    hook_token = _tensor_hook_runner.set(hook_runner)
    try:
        yield
    finally:
        _tensor_hook_runner.reset(hook_token)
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
    _Var = jt.Var
    saved = _rebind_save_for_backward_tensors(self, tensors, _Var)
    self._saved_tensors = saved
    recording = self.__dict__.get("_torch_autograd_recording", False)
    vers = []
    for t in saved:
        if t is None or (type(t) is not _Var and not isinstance(t, _Var)): vers.append(None)
        else:
            if recording and t._is_inference():
                raise RuntimeError("Inference tensors cannot be saved for backward. Please do not use Tensors created in inference mode in computation tracked by autograd.")
            if not t.is_finished: t._resolve_dynamic_layout_if_needed()
            vers.append(t._saved_storage_version())
    self._saved_versions = tuple(vers)


def save_for_forward(self, *tensors):
    """Save tensors for forward-mode AD (``jvp``) on the Function context."""
    self._saved_for_forward = tuple(tensors)


def mark_non_differentiable(self, *args):
    """Mark output tensors as non-differentiable without mutating caller tensors."""
    existing = getattr(self, "_non_differentiable", ())
    self._non_differentiable = existing + tuple(args)


def _saved_tensors(self):
    saved, versions = getattr(self, "_saved_tensors", ()), getattr(self, "_saved_versions", None)
    if versions:
        _Var = jt.Var
        for tensor, version in zip(saved, versions):
            if version is not None and isinstance(tensor, _Var):
                cur = tensor._saved_storage_version()
                if (tuple(cur) if type(version) is tuple else cur) != version:
                    raise RuntimeError("one of the variables needed for gradient computation has been modified by an inplace operation")
    return saved


def _sum_grad_to(grad, shape, *, requires_grad=True, fn_name=None, input_index=None):
    if grad is None or shape is None or not isinstance(grad, jt.Var):
        return grad
    gshape = tuple(int(s) for s in grad.shape)
    tshape = tuple(int(s) for s in shape)
    if gshape == tshape:
        return grad
    extra = len(gshape) - len(tshape)
    if extra < 0 or any(t != g and t != 1 for t, g in zip(tshape, gshape[extra:])):
        if requires_grad:
            name = f"Function {fn_name}" if fn_name is not None else "Function"
            index = f" at index {input_index}" if input_index is not None else ""
            raise RuntimeError(
                f"{name} returned an invalid gradient{index} - got {list(gshape)} "
                f"but expected shape compatible with {list(tshape)}")
        # A frozen input still needs a correctly placed placeholder.
        return _materialized_zero_like(grad, create_graph=False, shape=tshape)

    reduce_dims = tuple(range(extra)) + tuple(
        extra + i for i, (t, g) in enumerate(zip(tshape, gshape[extra:]))
        if t == 1 and g != 1)
    if extra and len(reduce_dims) > extra:
        return grad.sum(dims=reduce_dims, keepdims=True).reshape(tshape)
    return grad.sum(dims=reduce_dims, keepdims=(extra == 0))


_DIFF_DTYPE_CACHE = {}

def _is_diff_dtype(dt):
    e = _DIFF_DTYPE_CACHE.get(id(dt))
    if e is not None and e[0] is dt: return e[1]
    res = _jittor_dtype_name(dt).startswith(("float", "bfloat", "complex"))
    if len(_DIFF_DTYPE_CACHE) < 128: _DIFF_DTYPE_CACHE[id(dt)] = (dt, res)
    return res

def _ensure_diff_function_outputs(ctx, result):
    _Var, nd = jt.Var, ctx.__dict__.get("_non_differentiable_slots")
    if type(result) is _Var or isinstance(result, _Var):
        if (not nd or 0 not in nd) and _is_diff_dtype(result.dtype): result.start_grad()
    elif type(result) is tuple or type(result) is list or isinstance(result, (tuple, list)):
        for i, v in enumerate(result):
            if (type(v) is _Var or isinstance(v, _Var)) and (not nd or i not in nd) and _is_diff_dtype(v.dtype):
                v.start_grad()


_GRAPH_CAP_ACTIVE = getattr(jt.core, "graph_capture_active", None)
_STATE_CAP_ACTIVE = getattr(jt.core, "_state_capture_active", None)
_IS_COMPLEX_DTYPE_CACHE = {}
_NANO_STRING_TYPE = type(jt.core.NanoString("float32"))


def _detach_stopped(out, slots=None, alias_ids=None):
    _Var = jt.Var
    if isinstance(out, _Var):
        if ((slots is None and (out.requires_grad or (alias_ids and id(out) in alias_ids)))
                or (slots is not None and 0 in slots)):
            v = out.detach(); v.stop_grad(); return v
        return out
    if isinstance(out, (tuple, list)):
        fixed = None
        for i in (range(len(out)) if slots is None else slots):
            if i < len(out) and isinstance(out[i], _Var) and (
                slots is not None or out[i].requires_grad or (alias_ids and id(out[i]) in alias_ids)
            ):
                if fixed is None: fixed = list(out)
                dv = out[i].detach(); dv.stop_grad(); fixed[i] = dv
        if fixed is not None:
            return tuple(fixed) if isinstance(out, tuple) else list(fixed)
        return tuple(out) if (isinstance(out, tuple) and type(out) is not tuple) else out
    return out


def _call_record_inputs_ctx(ctx, cls, args, kw):
    if getattr(cls, "backward", None) is None: return _state()["native_function_call"](ctx, *args, **kw)
    if kw: raise TypeError("apply() takes no keyword arguments")
    _Var, no_grad_now, any_grad = jt.Var, bool(jt.flags.no_grad), False
    try:
        needs_l, shapes_l = [], (None if no_grad_now else [])
        for v in args:
            if type(v) is _Var or isinstance(v, _Var):
                rg = bool(v.requires_grad); needs_l.append(rg)
                if rg: any_grad = True
                if shapes_l is not None: shapes_l.append(tuple(v.shape))
            else:
                needs_l.append(False)
                if shapes_l is not None: shapes_l.append(None)
        ctx.needs_input_grad, ctx._fwd_input_shapes = tuple(needs_l), (shapes_l if any_grad else None)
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
        alias_ids = {id(v) for v in args if type(v) is _Var or isinstance(v, _Var)}
        return _detach_stopped(out, None, alias_ids)
    ctx._torch_caller_inputs = args
    try: out = ctx._run_call_impl(args, kw, _ensure_diff_function_outputs)
    finally: ctx.__dict__.pop("_torch_caller_inputs", None)
    d = ctx.__dict__
    rebinds = d.get("_taped_input_rebinds")
    if rebinds:
        versions = d.get("_saved_versions")
        if versions:
            ctx._saved_versions = tuple(([rebinds.get(v[0], v[0]), v[1], v[2]] if type(v) is list else (rebinds.get(v[0], v[0]), *v[1:])) if v is not None else None for v in versions)
    nd = d.get("_non_differentiable_slots")
    if nd: out = _detach_stopped(out, nd)
    try:
        outs = out if isinstance(out, (tuple, list)) else (out,)
        # Keep each logical device, including its index, across backward scopes.
        ctx._fwd_outputs = [
            (tuple(o.shape), o.dtype, o.device, type(o)) if isinstance(o, _Var) else None
            for o in outs]
    except EXPECTED as exc:
        swallowed("torch/installers/autograd.py _call_record_inputs: outs = out if isinstance(out, (tuple, list)) else (out,)", exc)
        ctx._fwd_outputs = None
    return out

def _call_record_inputs(self, *args, **kw):
    cls = type(self)
    if getattr(cls, "backward", None) is None: return _state()["native_function_call"](self, *args, **kw)
    return _call_record_inputs_ctx(self._new_call_context(), cls, args, kw)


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
                    shp, raw_dt, device, otype = outs[i]
                    with tensor_frontend(otype, device=device):
                        go[i] = jt.zeros(shp, dtype=_jittor_dtype_name(raw_dt))
                    go[i].stop_grad()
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
    needs = getattr(self, "needs_input_grad", None)
    tensor_index = 0
    for i in range(min(len(grads), len(shapes))):
        if shapes[i] is None:
            continue
        requires_grad = needs is None or i >= len(needs) or bool(needs[i])
        grads[i] = _sum_grad_to(
            grads[i], shapes[i], requires_grad=requires_grad,
            fn_name=type(self).__name__, input_index=tensor_index)
        tensor_index += 1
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
        if _is_meta_var(out):
            return get_install_context(jt).target_namespace.zeros((), dtype=out.dtype, device="meta", requires_grad=True)
        pb = out.placement_backend
        if pb == 0 and jt.flags.use_cuda:
            with jt.flag_scope(use_cuda=0): return jt.core.ops.array(0.0).cpu()
        z = jt.core.ops.array(0.0)
        return z.to_device(out.device_id) if (pb > 0 and out.device_id >= 0 and out.device_id != jt.flags.device_id) else z
    def grad(self, grad_out): return self._seed


def _materialized_zero_like(inp, create_graph, *, shape=None):
    # Frozen inputs may need a different shape. Keep frontend device
    # objects on both paths, including scalar and zero-length gradients.
    torch_ns = get_install_context(jt).target_namespace
    if shape is None:
        shape = tuple(inp.shape)
    zero = torch_ns.zeros(shape, dtype=inp.dtype, device=inp.device)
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
        # Core autograd already seeds a scalar root with one. Reduce
        # higher-rank singletons so multiple VJP terms stay scalar.
        return out if out.ndim == 0 else out.sum()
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
        out_meta = bool(getattr(out, "_is_meta", False) or getattr(out, "_jittor_torch_meta", False))
        w_meta = bool(getattr(w, "_is_meta", False) or getattr(w, "_jittor_torch_meta", False))
        if out_meta or w_meta:
            if out_meta != w_meta:
                raise RuntimeError("Expected all tensors to be on the same device, but grad_outputs and outputs are on different devices")
        else:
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
    return _combine_vjp_terms(terms)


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
    with jt.enable_grad():
        loss = _build_vjp_loss(outs, gos, create_graph=bool(create_graph),
                               allow_non_scalar_none=False)
        hook_results = _GradHookResults(ins, create_graph)
        with _create_graph_scope(create_graph, hook_results):
            with _backward_callbacks():
                if create_graph or _step_capture.active() or _step_capture.tracing():
                    gs = list(jt.core.grad_optional(loss, ins, rg, True))
                    prepared = False
                else:
                    gs, prepared = jt.core._grad_optional_prepare(
                        loss, ins, rg, False, hook_results)
    missing = [i for i, value in enumerate(gs) if value is None]
    if missing and materialize_grads:
        for i in missing:
            gs[i] = _materialized_zero_like(ins[i], create_graph)
    elif missing and not allow_unused:
        raise RuntimeError(
            "One of the differentiated Tensors appears to not have been "
            "used in the graph. Set allow_unused=True if this is desired.")
    # Native preparation already stopped the results (detaching aliases)
    # when all dtypes matched. Materialized zeros are stopped above too.
    if prepared:
        return tuple(gs)
    # Each public gradient has its input dtype, including promoted concat.
    for i, gradient in enumerate(gs):
        if gradient is None:
            continue
        if gradient.dtype != ins[i].dtype:
            gradient = gradient.cast(ins[i].dtype)
        if hook_results:
            observed = hook_results.recover(ins[i], gradient)
            if observed is not None:
                gs[i] = observed
                continue
        if not create_graph:
            # Clear requires_grad on a copy, preserving the caller's graph.
            gradient = gradient.detach().stop_grad()
        gs[i] = gradient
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
    get_install_context(jt).target_namespace.Tensor.backward(
        loss, retain_graph=retain_graph, create_graph=create_graph, inputs=inputs)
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
        self.pack_hook, self.unpack_hook = pack_hook, unpack_hook
    def __enter__(self): return self
    def __exit__(self, *args): return False


class save_on_cpu(saved_tensors_hooks):
    def __init__(self, pin_memory=False, device_type="cuda"): super().__init__(None, None)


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

    @classmethod
    def apply(cls, *args, **kw):
        if cls.__call__ is _call_record_inputs and cls._new_call_context is jt.Function._new_call_context:
            return _call_record_inputs_ctx(cls(), cls, args, kw)
        return cls()(*args, **kw)

    def _rebind_saved_inputs(self, taped_inputs, input_sources=None):
        d = self.__dict__
        if d.pop("_jt_direct_caller_inputs", False): return
        if d.pop("_saved_tensors_rebound", False):
            st, prev = d.pop("_saved_tensors", None), d.get("_taped_input_rebinds")
            try: super()._rebind_saved_inputs(taped_inputs, input_sources)
            finally:
                if st is not None: d["_saved_tensors"] = st
                _merge_saved_rebinds(self, prev)
            return
        super()._rebind_saved_inputs(taped_inputs, input_sources)

    def execute(self, *args, **kwargs):
        cls, d, _Var = type(self), self.__dict__, jt.Var
        callers, input_ids = d.pop("_torch_caller_inputs", ()), None
        if callers:
            d["_torch_autograd_recording"] = True
            uses_triton = getattr(cls, "_jt_uses_triton", False)
            if (uses_triton and not jt.flags.keep_graph
                    and not (_GRAPH_CAP_ACTIVE and _GRAPH_CAP_ACTIVE())
                    and not (_STATE_CAP_ACTIVE and _STATE_CAP_ACTIVE())):
                fwd_args, origins, input_ids, has_direct = [], {}, set(), False
                for t, c in zip(args, callers):
                    if t is not c and (type(t) is _Var or isinstance(t, _Var)) and (type(c) is _Var or isinstance(c, _Var)):
                        if not t.is_finished and c.is_finished and t._producer_name() == "tape":
                            fwd_args.append(c); input_ids.add(id(c)); has_direct = True
                        else: fwd_args.append(t); input_ids.add(id(t)); origins[id(t)] = c
                    else:
                        fwd_args.append(t)
                        if type(t) is _Var or isinstance(t, _Var): input_ids.add(id(t))
                if has_direct:
                    args = tuple(fwd_args)
                    if not origins: d["_jt_direct_caller_inputs"] = True
                if origins:
                    self._torch_saved_input_origins = origins
                    self._torch_saved_input_vids = {t.id: c for t, c in zip(args, callers) if id(t) in origins}
            else:
                input_ids = {id(t) for t in args if type(t) is _Var or isinstance(t, _Var)}
                pairs = [(t, c) for t, c in zip(args, callers) if t is not c and isinstance(t, _Var) and isinstance(c, _Var)]
                if pairs:
                    self._torch_saved_input_origins = {id(t): c for t, c in pairs}
                    self._torch_saved_input_vids = {t.id: c for t, c in pairs}
        try:
            with jt.no_grad():
                setup_context = getattr(cls, "setup_context", None)
                if setup_context is not None:
                    result = cls.forward(*args, **kwargs); setup_context(self, args, result)
                else: result = cls.forward(self, *args, **kwargs)
        finally:
            d.pop("_torch_autograd_recording", None)
            d.pop("_torch_saved_input_origins", None)
            d.pop("_torch_saved_input_vids", None)
            non_diff = d.pop("_non_differentiable", ())
        detach_ids = input_ids
        if non_diff:
            nd_ids = {id(v) for v in non_diff if isinstance(v, _Var)}
            values = result if isinstance(result, (tuple, list)) else (result,)
            self._non_differentiable_slots = {i for i, v in enumerate(values) if isinstance(v, _Var) and id(v) in nd_ids}
            detach_ids = (detach_ids | nd_ids) if detach_ids else nd_ids
        if detach_ids:
            if type(result) is _Var or isinstance(result, _Var):
                if id(result) in detach_ids: result = result.detach()
            elif isinstance(result, (tuple, list)):
                out_list = None
                for i, v in enumerate(result):
                    if isinstance(v, _Var) and id(v) in detach_ids:
                        if out_list is None: out_list = list(result)
                        out_list[i] = v.detach()
                if out_list is not None:
                    result = tuple(out_list) if isinstance(result, tuple) else list(out_list)
                elif isinstance(result, tuple) and type(result) is not tuple:
                    result = tuple(result)
        return result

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


def once_differentiable(function): return function
def set_detect_anomaly(*args, **kwargs): return contextlib.nullcontext()
def detect_anomaly(*args, **kwargs): return contextlib.nullcontext()

class record_function(_profiler.record_function):
    """``torch.autograd.profiler.record_function``: a named range in the trace."""

def emit_nvtx(*args, **kwargs): return _PlaceholderContext()
def kineto_available(): return False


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
