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
    aliases = None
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
                    # Repeated saves of one holder must share its replacement.
                    # Distinct holders can share a Var id, so key by Python identity.
                    if aliases is None:
                        aliases = {}
                    key = id(t)
                    if key not in aliases:
                        aliases[key] = c._alias()
                    out.append(aliases[key])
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
