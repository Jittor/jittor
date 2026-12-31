"""Tensor hook dispatch and gradient recovery for torch.autograd.grad."""
from contextlib import nullcontext

import jittor as jt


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
