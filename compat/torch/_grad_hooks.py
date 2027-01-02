"""Tensor hook dispatch and gradient recovery for torch.autograd.grad."""
from contextlib import nullcontext

import jittor as jt
import numpy as np
from jittor._core.dtypes import dtype_name as _jittor_dtype_name


class _GradHookResults(dict):
    """Preserve hook tensors across a single native grad traversal."""

    def __init__(self, inputs, create_graph):
        self.create_graph = create_graph
        self.inputs = inputs
        self.targets = None

    def _replacement(self, gradient):
        # Addition backward can forward a replacement to another hook or
        # directly to an unhooked target. A later callback may have rebound
        # the saved Python holder, in which case only the native Var is valid.
        result = self.get(gradient.id)
        if result is not None:
            return result if result.id == gradient.id else gradient

    def __call__(self, hooks, gradient):
        engine_id = gradient.id
        incoming = self._replacement(gradient)
        with nullcontext() if self.create_graph else jt.no_grad():
            if incoming is None:
                incoming = gradient if self.create_graph else gradient.detach()
            incoming_id = incoming.id
            version = incoming._autograd_version()
            result = hooks._run(incoming)

        # A nonterminal target reports its pre-hook gradient. Its detached
        # wrapper has a different ID and belongs only to this registry.
        if self.targets is None:
            self.targets = {getattr(t, "_jittor_gradient_hooks", None) for t in self.inputs}
        if hooks in self.targets:
            self[hooks, engine_id] = incoming_id, incoming
        if (result is incoming and incoming.id == incoming_id
                and incoming._autograd_version() == version):
            return gradient

        # A hook can rebind its argument in place. Send the actual result
        # through native shape, dtype and device validation in that case too.
        self[result.id] = result
        return result

    def recover(self, target, gradient):
        result = self._replacement(gradient)
        if result is not None:
            return result
        hooks = getattr(target, "_jittor_gradient_hooks", None)
        observed = self.get((hooks, gradient.id))
        if observed is not None:
            incoming_id, incoming = observed
            if incoming.id == incoming_id:
                return incoming


def _rebind_save_for_backward_tensors(ctx, tensors, var_type):
    """Map taped Function inputs and their aliases back to caller Vars, recording rebinds."""
    d = ctx.__dict__
    origins = d.get("_torch_saved_input_origins")
    vid_origins = d.get("_torch_saved_input_vids")
    if not origins and not vid_origins:
        return tensors
    out = []
    rebinds = None
    for t in tensors:
        if t is not None and (type(t) is var_type or isinstance(t, var_type)):
            c = origins.get(id(t)) if origins else None
            if c is not None:
                if rebinds is None:
                    rebinds = {}
                rebinds[t.id] = c.id
                out.append(c)
                continue
            if vid_origins:
                c = vid_origins.get(t.id)
                if c is not None:
                    if rebinds is None:
                        rebinds = {}
                    rebinds[t.id] = c.id
                    out.append(c._alias())
                    continue
        out.append(t)
    ctx._saved_tensors_rebound = True
    if rebinds:
        prev = d.get("_taped_input_rebinds")
        if prev is None:
            ctx._taped_input_rebinds = rebinds
        else:
            prev.update(rebinds)
    return tuple(out)


def _merge_saved_rebinds(ctx, prev):
    if not prev:
        return
    d = ctx.__dict__
    cur = d.get("_taped_input_rebinds")
    if cur is None or cur is prev:
        d["_taped_input_rebinds"] = prev
    else:
        merged = dict(prev)
        merged.update(cur)
        d["_taped_input_rebinds"] = merged


def _is_meta_var(v):
    return bool(getattr(v, "_is_meta", False) or getattr(v, "_jittor_torch_meta", False))


def _vjp_term_device_key(v):
    if _is_meta_var(v):
        return ("meta", -1)
    pb = int(v.placement_backend)
    if pb == 0 or (pb < 0 and not jt.flags.use_cuda):
        return ("cpu", -1)
    dev = int(v.device_id)
    if dev < 0:
        dev = int(jt.flags.device_id) if jt.flags.use_cuda else 0
    return (pb if pb > 0 else 1, dev)


class _MultiRootVJP(jt.Function):
    """Aggregate scalar VJP terms across distinct devices without cross-device ops."""

    def execute(self, *terms):
        from .context import get_install_context
        specs = []
        first_real = None
        for t in terms:
            key = _vjp_term_device_key(t)
            specs.append((tuple(t.shape), t.dtype, t.device))
            if first_real is None and key[0] != "meta":
                first_real = (t.dtype, t.device)
        self._term_specs = tuple(specs)
        torch_ns = get_install_context(jt).target_namespace
        if first_real is None:
            return torch_ns.zeros((), dtype=terms[0].dtype, device="meta", requires_grad=True)
        return torch_ns.zeros((), dtype=first_real[0], device=first_real[1], requires_grad=True)

    def grad(self, grad_out):
        from .context import get_install_context
        torch_ns = get_install_context(jt).target_namespace
        out_grads = []
        for shape, dtype, dev in self._term_specs:
            g = torch_ns.ones(shape, dtype=dtype, device=dev).detach()
            g.stop_grad()
            out_grads.append(g)
        return tuple(out_grads)


def _combine_vjp_terms(terms):
    if len(terms) == 1:
        return terms[0]
    first_key = _vjp_term_device_key(terms[0])
    if all(_vjp_term_device_key(t) == first_key for t in terms[1:]):
        loss = terms[0]
        for term in terms[1:]:
            loss = loss + term
        return loss
    return _MultiRootVJP()(*terms)


_IS_COMPLEX_DTYPE_CACHE = {}
_NANO_STRING_TYPE = type(jt.core.NanoString("float32"))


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
            return __import__('jittor.compat.torch.context', fromlist=['get_install_context']).get_install_context(jt).target_namespace.zeros((), dtype=out.dtype, device="meta", requires_grad=True)
        pb = out.placement_backend
        if pb == 0 and jt.flags.use_cuda:
            with jt.flag_scope(use_cuda=0): return jt.core.ops.array(0.0).cpu()
        z = jt.core.ops.array(0.0)
        return z.to_device(out.device_id) if (pb > 0 and out.device_id >= 0 and out.device_id != jt.flags.device_id) else z
    def grad(self, grad_out): return self._seed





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
    if not out_complex:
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
        if create_graph and getattr(w, "requires_grad", False):
            seed = w
        else:
            seed = w.detach() if (getattr(w, "requires_grad", False) or w._has_gradient_edge()) else w
            if seed is not w:
                seed.stop_grad()
        fn = _VJPSeedDirect(); fn._seed = seed
        return fn(out)
    if create_graph and getattr(w, "requires_grad", False):
        return _VJPSeed()(out, w)
    w_det = w.detach()
    w_det.stop_grad()
    return (out * w_det.conj()).real.sum()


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



_COMPLEX_GRAD_FOR_REAL_ERR = (
    "Expected isFloatingType(grad.scalar_type()) || (input_is_complex == grad_is_complex) "
    "to be true, but got false.  (Could this error message be improved?  "
    "If so, please report an enhancement request to PyTorch.)"
)


def _materialized_zero_like(inp, create_graph, *, shape=None):
    from .context import get_install_context
    torch_ns = get_install_context(jt).target_namespace
    if shape is None:
        shape = tuple(inp.shape)
    zero = torch_ns.zeros(shape, dtype=inp.dtype, device=inp.device)
    if create_graph:
        zero.start_grad()
    else:
        zero.stop_grad()
    return zero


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
        return _materialized_zero_like(grad, create_graph=False, shape=tshape)
    reduce_dims = tuple(range(extra)) + tuple(
        extra + i for i, (t, g) in enumerate(zip(tshape, gshape[extra:]))
        if t == 1 and g != 1)
    if extra and len(reduce_dims) > extra:
        return grad.sum(dims=reduce_dims, keepdims=True).reshape(tshape)
    return grad.sum(dims=reduce_dims, keepdims=(extra == 0))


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


from ._gradcheck import (  # noqa: E402, F401
    GradcheckError,
    _gradcheck_evaluate,
    _gradcheck_numpy,
    _gradcheck_outputs,
    _gradcheck_perturbed,
    _gradcheck_real_vector,
    _gradcheck_unit_weights,
    _gradcheck_var,
    gradcheck,
    gradgradcheck,
)
