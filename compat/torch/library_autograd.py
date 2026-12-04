"""Actual registered custom-op backward execution and saved-tensor ownership.

Registration and dispatch stay in library.py; this module owns only the native
Function/tape boundary and the context consumed by a registered backward.
"""
from typing import Any, Optional, Tuple, cast
import jittor as jt


class _AutogradContext:
    """The ``ctx`` handed to a torch.library register_autograd backward."""

    def __init__(self):
        self._saved_tensors: Tuple[Any, ...] = ()
        self._saved_versions: Tuple[Optional[Tuple[int, int, int]], ...] = ()

    def save_for_backward(self, *tensors):
        import jittor as jt

        self._saved_tensors = tuple(tensors)
        self._saved_versions = cast(Tuple[Optional[Tuple[int, int, int]], ...], tuple(
            (tuple(t._saved_storage_version()) if isinstance(t, jt.Var) else None) for t in tensors)
        )

    @property
    def saved_tensors(self):
        import jittor as jt

        for tensor, version in zip(self._saved_tensors, self._saved_versions):
            if isinstance(tensor, jt.Var) and version is not None \
                    and tuple(tensor._saved_storage_version()) != version:
                raise RuntimeError(
                    "one of the variables needed for gradient computation has "
                    "been modified by an inplace operation")
        return self._saved_tensors


def _call_with_registered_autograd(op, function, args, kwargs):
    """Run the forward inside a jt.Function so the registered backward runs.

    ``register_autograd`` used to write ``op._backward`` and ``op._setup_context``
    and nothing in the tree ever read them again.  A custom operator whose
    forward leaves the tape (any op implemented with numpy, a C++ extension, or
    an explicit stop_grad) therefore produced gradients of exactly zero, with
    no error -- the model trained, and that operator never learned.
    """
    import jittor as jt

    if getattr(jt.flags, "no_grad", 0):
        return function(*args, **kwargs)
    slots = [i for i, value in enumerate(args)
             if isinstance(value, jt.Var) and value.requires_grad]
    if not slots:
        return function(*args, **kwargs)

    return _LibraryAutograd(op, function, args, kwargs, slots)(
        *[args[slot] for slot in slots])


class _LibraryAutograd(jt.Function):
    """One native taped call; configuration is copied into its call context."""

    def __init__(self, op, function, args, kwargs, slots):
        self.op, self.function = op, function
        self.args, self.kwargs, self.slots = args, kwargs, slots

    def execute(self, *taped):
        full = list(self.args)
        for slot, value in zip(self.slots, taped):
            full[slot] = value
        self._ctx = _AutogradContext()
        output = self.function(*full, **self.kwargs)
        if self.op._setup_context is not None:
            self.op._setup_context(self._ctx, tuple(full), output)
        # A registered backward, rather than the kernel's internal graph,
        # owns differentiation. Under explicit-requires-grad policy a detached
        # forward result stays stopped unless it is enabled before native tape
        # construction. Integer/bool outputs remain non-differentiable.
        from jittor._core.dtypes import dtype_name
        outputs = output if isinstance(output, (tuple, list)) else (output,)
        for value in outputs:
            if isinstance(value, jt.Var) and dtype_name(value.dtype).startswith(
                    ("float", "bfloat", "complex")):
                value.start_grad()
        return output

    def grad(self, *grads):
        produced = self.op._backward(self._ctx, *grads)
        if not isinstance(produced, (tuple, list)):
            produced = (produced,)
        return tuple(produced[slot] if slot < len(produced) else None
                     for slot in self.slots)
