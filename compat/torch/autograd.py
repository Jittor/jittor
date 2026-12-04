"""Stable Torch autograd owners over the native Var/Op differentiation graph.

Installation publishes these objects. Native delegates belong to InstallContext;
Function input/output bookkeeping belongs to each native one-shot call context.
"""
import contextlib
import typing as _typing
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


def save_for_backward(self, *tensors):
    # Forward receives native input tapes. Saving a direct input must retain
    # the caller's gradient edge so a differentiable backward can reach it.
    origins = getattr(self, "_torch_saved_input_origins", {})
    self._saved_tensors = tuple(origins.get(id(t), t) for t in tensors)
    # Keep the existing holder-rebinding guard on the tensors actually saved.
    # Forward intermediates retain their own identity and history.
    self._saved_versions = tuple(
        (tuple(t._saved_storage_version()) if isinstance(t, jt.Var) else None)
        for t in self._saved_tensors)


def save_for_forward(self, *tensors):
    """Save tensors for forward-mode AD (``jvp``) on the Function context."""
    self._saved_for_forward = tuple(tensors)


def mark_non_differentiable(self, *args):
    """Mark output tensors as non-differentiable so they receive no gradient."""
    existing = getattr(self, "_non_differentiable", ())
    self._non_differentiable = existing + tuple(args)
    for tensor in args:
        if isinstance(tensor, jt.Var):
            tensor.stop_grad()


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
    # Incompatible element counts: the returned grad does not correspond to
    # this input's true gradient. A custom Function may return a fully-shaped
    # grad for an input it actually ignores (3DGS's rasterizer returns a
    # [P,C] grad for the EMPTY placeholder inputs colors_precomp / cov3Ds_precomp
    # that aren't requires_grad in torch). torch discards grads for such
    # inputs; emulate by returning a correctly-shaped zero (jittor still tapes
    # the placeholder Var, so it needs a shape-matching grad, not None).
    tgt_items = 1
    for s in shape:
        tgt_items *= int(s)
    g_items = 1
    for s in gshape:
        g_items *= int(s)
    if tgt_items == 0 or (tgt_items != g_items and g_items % max(tgt_items, 1) != 0):
        # The returned grad cannot be reduced to this input's shape by any
        # broadcast rule, so it is almost certainly a mistake in the
        # Function's backward. Substituting zeros keeps the 3DGS-style
        # placeholder case working, but doing it SILENTLY hides a genuinely
        # wrong backward -- the gradient just becomes zero and the model
        # quietly stops learning through that input.
        import warnings as _warnings
        _warnings.warn(
            "a custom autograd Function returned a gradient of shape %s "
            "for an input of shape %s; the element counts (%d vs %d) are "
            "not broadcast-compatible, so a zero gradient is used for that "
            "input. Check the backward's return order."
            % (tuple(gshape), tuple(shape), g_items, tgt_items),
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


def _call_record_inputs(self, *args, **kw):
    # Native Jittor Functions provide grad() directly and do not need any
    # torch ctx bookkeeping. ACL uses many such Functions in model hot
    # paths, so avoid recording shapes and requires-grad state for them.
    if getattr(type(self), "backward", None) is None:
        return _state()["native_function_call"](self, *args, **kw)
    # Everything below is recorded on the CALL CONTEXT, never on the
    # Function instance. jittor's Function runs each call against a
    # one-shot context (a shallow copy of the instance), which is the
    # object handed to forward() and to backward() as torch's `ctx`.
    # Recording on `self` used to look like it worked because the context
    # is copied from the instance at the start of the call -- but only for
    # the values written BEFORE the call. `_fwd_outputs`, written after it,
    # never reached the backward at all, so materialize_grads silently did
    # nothing and a Function with an unused output got None where torch
    # gives zeros. Building the context here and running the call against
    # it puts all three on the object that backward() actually reads.
    ctx = self._new_call_context()
    # capture forward input shapes (positional only -- jittor only tapes those)
    try:
        ctx._fwd_input_shapes = [
            (tuple(v.shape) if isinstance(v, jt.Var) else None) for v in args]
    except EXPECTED as exc:
        swallowed("torch/installers/autograd.py _call_record_inputs: ctx._fwd_input_shapes = [", exc)
        ctx._fwd_input_shapes = None
    # torch.autograd.Function exposes `ctx.needs_input_grad`: one bool per
    # argument PASSED to apply(), True iff it is a tensor requiring grad.
    # Custom Functions branch on it (e.g. flex_gemm spconv:
    # `need_grad = any(ctx.needs_input_grad)`).
    #
    # Checked against real torch 2.12: `apply(a, b, 3.0)` gives three flags
    # and `apply(a, b)` on a `forward(ctx, a, b, c=1.0)` gives *two* -- the
    # tuple follows the call, not the signature -- and `apply()` rejects
    # keyword arguments outright. The positional tuple below therefore
    # already matches torch; what did not match was the failure mode of a
    # keyword call, which fell through to jittor's Function.__call__ and
    # raised "Function.__call__() got an unexpected keyword argument".
    # Reject it here with torch's own wording instead.
    if kw:
        raise TypeError("apply() takes no keyword arguments")
    try:
        ctx.needs_input_grad = tuple(
            bool(isinstance(v, jt.Var) and v.requires_grad) for v in args)
    except EXPECTED as exc:
        swallowed("torch/installers/autograd.py _call_record_inputs: ctx.needs_input_grad = tuple(", exc)
        ctx.needs_input_grad = tuple(isinstance(v, jt.Var) for v in args)
    # Torch custom Functions own their backward edge even when forward()
    # returns input.detach(). Clear the stop-grad bit before Jittor tapes the
    # output, or DeepSpeed ZeRO-3's backward-hook wrapper loses that edge.
    wrap_execute = any(ctx.needs_input_grad) and not jt.flags.no_grad
    if wrap_execute:
        execute = ctx.execute

        def execute_with_grad(*forward_args, **forward_kw):
            result = execute(*forward_args, **forward_kw)
            values = result if isinstance(result, (tuple, list)) else (result,)
            non_diff = {id(v) for v in getattr(ctx, "_non_differentiable", ())}
            for value in values:
                if (isinstance(value, jt.Var)
                        and id(value) not in non_diff
                        and _jittor_dtype_name(value.dtype).startswith(("float", "bfloat", "complex"))):
                    value.start_grad()
            return result

        ctx.execute = execute_with_grad
    ctx._torch_caller_inputs = args
    try:
        out = ctx._run_call(*args, **kw)
    finally:
        # The temporary closure holds a bound execute(ctx). Leaving it on ctx
        # forms a Python cycle and prolongs saved device allocations until GC.
        if wrap_execute:
            ctx.__dict__.pop("execute", None)
        ctx.__dict__.pop("_torch_caller_inputs", None)
    # jittor's Function swaps the saved taped inputs onto the caller's Vars
    # after forward (so backward stays differentiable, see
    # `Function._rebind_saved_inputs`); that is not an in-place edit.
    rebinds = getattr(ctx, "_taped_input_rebinds", None)
    versions = getattr(ctx, "_saved_versions", None)
    if rebinds and versions:
        ctx._saved_versions = tuple(
            (rebinds.get(v[0], v[0]), *v[1:]) if v is not None else None
            for v in versions)
    # Capture each forward OUTPUT's (shape, dtype) so the grad bridge can
    # materialize a zeros grad for outputs that don't reach the backward'd
    # scalar (torch's materialize_grads=True; see grad() below).
    try:
        outs = out if isinstance(out, (tuple, list)) else (out,)
        ctx._fwd_outputs = [
            (tuple(o.shape), _jittor_dtype_name(o.dtype)) if isinstance(o, jt.Var) else None
            for o in outs]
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
    # output that doesn't reach the backward'd scalar, but torch passes
    # zeros_like(output) for FLOATING-point outputs (int/bool ones stay
    # None — non-differentiable). 3DGS's rasterizer returns (color, radii,
    # depth); a colour-only loss leaves depth's grad None, yet the C++
    # backward requires a real zero tensor for it.
    if getattr(self, "_materialize_grads", True) and any(
            g is None for g in grad_outputs):
        outs = getattr(self, "_fwd_outputs", None)
        if outs is not None:
            go = list(grad_outputs)
            for i in range(min(len(go), len(outs))):
                if go[i] is None and outs[i] is not None:
                    shp, dt = outs[i]
                    if not any(t in dt for t in ("int", "bool", "uint")):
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
    # reduce each input-grad to its forward input shape (torch broadcast bwd)
    for i in range(min(len(grads), len(shapes))):
        grads[i] = _sum_grad_to(grads[i], shapes[i])
    return grads[0] if single else tuple(grads)


def _as_list(x):
    if isinstance(x, jt.Var):
        return [x]
    return list(x)


def _is_complex_var(var):
    from jittor._core.dtypes import dtype_name as _dtype_name
    return isinstance(var, jt.Var) and _dtype_name(var.dtype).startswith("complex")


class _VJPSeed(jt.Function):
    """Form the real VJP inner product without differentiating ``seed`` in this pass."""

    def execute(self, out, seed):
        self._seed = seed
        if _is_complex_var(out):
            return (out * seed.conj()).real.sum()
        return (out * seed).sum()

    def grad(self, grad_out):
        return grad_out * self._seed, None


def _vjp_term(out, weight, *, create_graph, allow_non_scalar_none=False):
    if weight is None:
        if not allow_non_scalar_none and isinstance(out, jt.Var) and out.numel() != 1:
            raise RuntimeError(
                "grad can be implicitly created only for scalar outputs "
                "(got output shape(s) %s); pass grad_outputs="
                % str(tuple(out.shape)))
        return out.real.sum() if _is_complex_var(out) else out.sum()
    w = weight if isinstance(weight, jt.Var) else jt.array(weight)
    if tuple(w.shape) != tuple(out.shape):
        raise RuntimeError(
            "Mismatch in shape: grad_output[0] has a shape of %s and "
            "output[0] has a shape of %s." % (tuple(w.shape), tuple(out.shape)))
    w = w.cast(out.dtype)
    if create_graph and getattr(w, "requires_grad", False):
        return _VJPSeed()(out, w)
    w_det = w.detach()
    w_det.stop_grad()
    if _is_complex_var(out):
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


def grad(outputs, inputs, grad_outputs=None, retain_graph=None,
         create_graph=False, only_inputs=True, allow_unused=None,
         is_grads_batched=False, materialize_grads=False, **kw):
    # torch.autograd.grad(outputs, inputs, ...) -> tuple of grads, one per
    # input. jittor's jt.grad takes a single scalar loss; when several
    # outputs (or grad_outputs weights) are given, reduce them to one scalar
    # via sum(grad_outputs * output), matching torch's vector-Jacobian product.
    outs = _as_list(outputs)
    ins = _as_list(inputs)
    if any(not o._has_gradient_edge() for o in outs):
        raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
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
        norm_gos: _typing.List[_typing.Any] = []
        for o, w in zip(outs, batched_gos):
            if w is None:
                raise RuntimeError(
                    "grad_outputs cannot contain None when is_grads_batched=True")
            w_var = w if isinstance(w, jt.Var) else jt.array(w)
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
        for idx in range(_typing.cast(int, batch_size)):
            slice_gos = [w[idx] for w in norm_gos]
            per_batch.append(grad(
                outs, ins, grad_outputs=slice_gos,
                retain_graph=(True if idx + 1 < _typing.cast(int, batch_size) else rg),
                create_graph=create_graph, only_inputs=only_inputs,
                allow_unused=allow_unused, is_grads_batched=False,
                materialize_grads=materialize_grads))
        stacked: _typing.List[_typing.Optional[jt.Var]] = []
        for inp_idx, inp in enumerate(ins):
            items = [row[inp_idx] for row in per_batch]
            if all(item is None for item in items):
                stacked.append(None)
            elif batch_size == 0:
                empty = jt.zeros((0,) + tuple(inp.shape), dtype=inp.dtype)
                if create_graph:
                    empty.start_grad()
                else:
                    empty.stop_grad()
                stacked.append(empty)
            else:
                stacked.append(jt.stack(items, dim=0))
        return tuple(stacked)
    gos = None if grad_outputs is None else _as_list(grad_outputs)
    with jt.enable_grad():
        loss = _build_vjp_loss(outs, gos, create_graph=bool(create_graph),
                               allow_non_scalar_none=False)
        with _create_graph_scope(create_graph):
            with _backward_callbacks():
                gs = list(jt.core.grad_optional(loss, ins, rg))
    missing = [i for i, value in enumerate(gs) if value is None]
    if missing and materialize_grads:
        for i in missing:
            gs[i] = jt.zeros_like(ins[i])
            if create_graph:
                gs[i].start_grad()
            else:
                gs[i].stop_grad()
    elif missing and not allow_unused:
        raise RuntimeError(
            "One of the differentiated Tensors appears to not have been "
            "used in the graph. Set allow_unused=True if this is desired.")
    # Each public gradient has its input dtype, including promoted concat.
    for i, gradient in enumerate(gs):
        if gradient is not None and gradient.dtype != ins[i].dtype:
            gs[i] = gradient.cast(ins[i].dtype)
    if not create_graph:
        # detach() severs the graph edge but leaves jittor's requires_grad
        # flag set, and torch reports requires_grad=False here; clear it on
        # the detached copy so the *returned* tensor answers like torch's
        # without touching the graph the caller may still be using.
        detached = []
        for g in gs:
            if isinstance(g, jt.Var):
                g = g.detach()
                g.stop_grad()
            detached.append(g)
        gs = detached
    return tuple(gs)


def _gradcheck_outputs(value):
    if isinstance(value, jt.Var):
        return [value]
    if isinstance(value, (tuple, list)) and value and all(
            isinstance(item, jt.Var) for item in value):
        return list(value)
    raise TypeError("gradcheck expects func to return a Tensor or a tuple of Tensors")


def _gradcheck_numpy(tensor):
    return np.array(tensor.detach().numpy(), dtype=np.float64, copy=True)


def _gradcheck_var(array, like):
    # jt.array infers and, without an explicit dtype, converts float64 data to
    # float32; pass the target dtype so central differences keep the input's
    # precision (a float32 round-trip makes eps=1e-6 meaningless).
    name = _jittor_dtype_name(like.dtype)
    out = jt.array(array, dtype=name)
    if _jittor_dtype_name(out.dtype) != name:
        out = out.cast(name)
    return out


def _gradcheck_perturbed(inputs, positions, column, element, delta):
    perturbed = list(inputs)
    position = positions[column]
    array = _gradcheck_numpy(inputs[position])
    array.reshape(-1)[element] += delta
    perturbed[position] = _gradcheck_var(array, inputs[position])
    return tuple(perturbed)


def _gradcheck_evaluate(func, inputs):
    with jt.no_grad():
        output = func(*inputs)
    arrays = [_gradcheck_numpy(item).reshape(-1) for item in _gradcheck_outputs(output)]
    return np.concatenate(arrays)


def gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True,
              check_undefined_grad=True, nondet_tol=0.0, check_grad_dtypes=False,
              check_batched_grad=False, check_forward_ad=False, check_backward_ad=True,
              fast_mode=False, masked=None):
    """Finite-difference gradient check against torch.autograd.grad.

    Supported surface: real floating-point CPU inputs, a ``func`` returning one
    Tensor or a tuple of Tensors, central differences with the given ``eps``,
    analytic Jacobians from :func:`torch.autograd.grad`, ``atol + rtol *
    |numeric|`` comparison, ``RuntimeError`` on mismatch (``False`` when
    ``raise_exception=False``) and ``True`` otherwise.  Only inputs that are
    floating point and require grad are checked; other inputs are constants.

    Not implemented (raises ``NotImplementedError`` when requested): complex
    inputs, forward-mode AD, batched gradients, sparse outputs and ``masked``.
    ``nondet_tol`` treats differences at or below it as equal.
    """
    if masked is not None:
        raise NotImplementedError("gradcheck(masked=...) is not implemented")
    if check_forward_ad:
        raise NotImplementedError("gradcheck(check_forward_ad=True) is not implemented")
    if check_batched_grad:
        raise NotImplementedError("gradcheck(check_batched_grad=True) is not implemented")
    if not check_backward_ad:
        raise NotImplementedError("gradcheck(check_backward_ad=False) is not implemented")
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)
    inputs = tuple(inputs)
    if not all(isinstance(item, jt.Var) or np.isscalar(item) for item in inputs):
        raise TypeError("gradcheck inputs must be tensors or scalars")
    positions = [index for index, tensor in enumerate(inputs)
                 if isinstance(tensor, jt.Var) and bool(tensor.requires_grad)
                 and "float" in _jittor_dtype_name(tensor.dtype)]
    if not positions:
        raise RuntimeError("gradcheck expects at least one floating-point input that requires grad")
    outputs = _gradcheck_outputs(func(*inputs))
    total = sum(int(output.numel()) for output in outputs)
    if total == 0:
        raise RuntimeError("gradcheck requires a non-empty output")
    checked = tuple(inputs[index] for index in positions)
    analytic = []
    for output in outputs:
        if int(output.numel()) == 1:
            weights = [jt.ones(output.shape, _jittor_dtype_name(output.dtype))]
        else:
            weights = []
            for flat_index in range(int(output.numel())):
                flat = jt.zeros(int(output.numel()), dtype=_jittor_dtype_name(output.dtype))
                flat[flat_index] = 1.0
                weights.append(flat.reshape(tuple(output.shape)))
        for weight in weights:
            grads = grad(output, checked, grad_outputs=weight,
                         retain_graph=True, allow_unused=True)
            partials = []
            for index, gradient in zip(positions, grads):
                size = int(inputs[index].numel())
                partials.append(np.zeros(size) if gradient is None
                           else _gradcheck_numpy(gradient).reshape(-1))
            analytic.append(partials)
    numeric = [[np.zeros(int(inputs[index].numel())) for index in positions]
               for _ in range(total)]
    for column, index in enumerate(positions):
        size = int(inputs[index].numel())
        for element in range(size):
            plus = _gradcheck_evaluate(
                func, _gradcheck_perturbed(inputs, positions, column, element, eps))
            minus = _gradcheck_evaluate(
                func, _gradcheck_perturbed(inputs, positions, column, element, -eps))
            difference = (plus - minus) / (2.0 * eps)
            for row in range(total):
                numeric[row][column][element] = difference[row]
    mismatches = []
    for row in range(total):
        for column in range(len(positions)):
            for element in range(int(inputs[positions[column]].numel())):
                actual = analytic[row][column][element]
                expected = numeric[row][column][element]
                # NaNs must fail even when both Jacobians contain them;
                # subtract-and-compare alone accepts NaN because NaN > tol
                # is false. isclose also rejects finite-vs-infinite entries.
                if np.isclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False):
                    continue
                difference = abs(actual - expected)
                if np.isfinite(difference) and nondet_tol and difference <= nondet_tol:
                    continue
                tolerance = atol + rtol * abs(expected)
                mismatches.append((row, column, element, actual, expected,
                                   difference, tolerance))

    if mismatches:
        detail = "; ".join(
            "output %d input %d element %d: analytic %r vs numeric %r (diff %r > %r)"
            % item for item in mismatches[:5])
        if raise_exception:
            raise RuntimeError("Jacobian mismatch for gradcheck: " + detail)
        return False
    return True


def backward(tensors, grad_tensors=None, retain_graph=None,
             create_graph=False, inputs=None, **kw):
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
                               allow_non_scalar_none=True)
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


    setattr(_call_record_inputs, "_torch_records_inputs", True)


class Function(jt.Function):
    """Torch-style callbacks with native per-call tape and context ownership."""

    def execute(self, *args, **kwargs):
        callers = self.__dict__.pop("_torch_caller_inputs", ())
        self._torch_saved_input_origins = {
            id(taped): caller for taped, caller in zip(args, callers)
            if isinstance(taped, jt.Var) and isinstance(caller, jt.Var)
        }
        try:
            # Only the custom backward edge is recorded. Input requires_grad
            # metadata remains available to kernels preparing backward buffers.
            with jt.no_grad():
                setup_context = getattr(type(self), "setup_context", None)
                if setup_context is not None:
                    result = type(self).forward(*args, **kwargs)
                    setup_context(self, args, result)
                    return result
                return type(self).forward(self, *args, **kwargs)
        finally:
            # Retain only explicitly saved tensors, not every call argument.
            self.__dict__.pop("_torch_saved_input_origins", None)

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
