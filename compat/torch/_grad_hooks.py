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
