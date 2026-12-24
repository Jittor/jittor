"""Device discovery, dispatch-key policy, and autograd bridge for the Torch operator library."""

import inspect
from typing import Any, Optional, Tuple, cast

import jittor as jt
from ..diagnostics import swallowed

# Dispatch keys, in the order torch's dispatcher would consider them for a real
# (non-meta) tensor of each residency. "Meta" is deliberately absent from all
# lists: a meta kernel returns a correctly-shaped tensor holding NOTHING, so
# serving a real call from it produces fake numbers silently.
_CUDA_DISPATCH_ORDER = (
    "CUDA", "AutogradCUDA",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "Autograd", "BackendSelect", "",
)
_CPU_DISPATCH_ORDER = (
    "CPU", "AutogradCPU",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "Autograd", "BackendSelect", "",
)
_NPU_DISPATCH_ORDER = (
    "PrivateUse1", "AutogradPrivateUse1",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "Autograd", "BackendSelect", "",
)
_FAKE_ONLY_KEYS = ("Meta", "FakeTensor", "SparseCPU", "SparseCUDA")


def _dispatch_order(residency):
    order = (_NPU_DISPATCH_ORDER if residency == "npu" else
             _CUDA_DISPATCH_ORDER if residency == "cuda" else _CPU_DISPATCH_ORDER)

    # Autocast is a thread-local dtype policy and its dispatch key outranks the
    # ordinary backend key in torch.  Query the policy for the tensor's actual
    # residency: a CPU autocast context must not affect a CUDA registration (or
    # vice versa), and an enabled=False nested context returns None here.
    from .amp import autocast_dtype

    if autocast_dtype(residency) is None:
        return order
    key = ("AutocastPrivateUse1" if residency == "npu" else
           "AutocastCUDA" if residency == "cuda" else "AutocastCPU")
    return (key,) + order


_CACHED_RESIDENCY_HELPERS = None


def _residency_helpers():
    global _CACHED_RESIDENCY_HELPERS
    if _CACHED_RESIDENCY_HELPERS is None:
        from .types import _accelerator_type, _var_is_cpu_resident
        _CACHED_RESIDENCY_HELPERS = (jt.Var, _accelerator_type, _var_is_cpu_resident)
    return _CACHED_RESIDENCY_HELPERS


def _var_residency(value, accelerator_type, var_is_cpu_resident):
    if var_is_cpu_resident(value):
        return "cpu"
    device = getattr(value, "device", None)
    kind = getattr(device, "type", None)
    if kind is None and isinstance(device, str):
        kind = device.split(":", 1)[0]
    if kind in ("npu", "privateuseone"):
        return "npu"
    if kind == "cuda":
        return "cuda"
    return accelerator_type()


def _walk_residency(value, var_type, accelerator_type, var_is_cpu_resident):
    if isinstance(value, var_type):
        return _var_residency(value, accelerator_type, var_is_cpu_resident)
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _walk_residency(item, var_type, accelerator_type, var_is_cpu_resident)
            if found is not None:
                return found
    return None


def _argument_residency(args, kwargs):
    """Actual logical backend of the first tensor, without materializing it."""
    var_type, accelerator_type, var_is_cpu_resident = _residency_helpers()
    if args and isinstance(args[0], var_type):
        return _var_residency(args[0], accelerator_type, var_is_cpu_resident)
    for value in args:
        found = _walk_residency(value, var_type, accelerator_type, var_is_cpu_resident)
        if found is not None:
            return found
    if kwargs:
        for value in kwargs.values():
            found = _walk_residency(value, var_type, accelerator_type, var_is_cpu_resident)
            if found is not None:
                return found
    return accelerator_type() if getattr(jt.flags, "use_cuda", 0) else "cpu"


def _device_type_to_dispatch_key(device_type):
    return {"default": "CompositeExplicitAutograd", "cpu": "CPU", "cuda": "CUDA",
            "meta": "Meta", "npu": "PrivateUse1", "privateuseone": "PrivateUse1",
            "xpu": "XPU", "hpu": "HPU", "mps": "MPS", "xla": "XLA",
            "ipu": "IPU"}.get(device_type, device_type)


class _AutogradContext:
    """The ``ctx`` handed to a torch.library register_autograd backward."""

    def __init__(self, saved_input_origins=None):
        self._saved_tensors: Tuple[Any, ...] = ()
        self._saved_versions: Tuple[Optional[Tuple[int, int, int]], ...] = ()
        self._saved_input_origins = saved_input_origins or {}

    def save_for_backward(self, *tensors):
        from .autograd import snapshot_saved_storage_version

        origins = self._saved_input_origins
        self._saved_tensors = tuple(origins.get(id(t), t) for t in tensors)
        self._saved_versions = cast(
            Tuple[Optional[Tuple[int, int, int]], ...],
            tuple(snapshot_saved_storage_version(t) for t in self._saved_tensors),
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
    if getattr(jt.flags, "no_grad", 0):
        return function(*args, **kwargs)
    sig_info = getattr(function, "_jittor_cached_sig_info", None)
    if sig_info is None:
        try:
            sig = inspect.signature(function)
            params = tuple(sig.parameters.values())
            has_var = any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params)
            has_kwonly = any(p.kind == inspect.Parameter.KEYWORD_ONLY for p in params)
            n_pos_params = sum(1 for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
            sig_info = (sig, n_pos_params, has_var, has_kwonly)
        except (TypeError, ValueError):
            sig_info = (None, -1, True, True)
        try:
            function._jittor_cached_sig_info = sig_info
        except (AttributeError, TypeError) as exc:
            swallowed("torch/_library_dispatch.py _call_with_registered_autograd: cache signature", exc)
    sig, n_pos_params, has_var, has_kwonly = sig_info
    if not kwargs and not has_var and not has_kwonly and len(args) == n_pos_params:
        slots = [i for i, value in enumerate(args)
                 if isinstance(value, jt.Var) and value.requires_grad]
        if not slots:
            return function(*args, **kwargs)
        return _LibraryAutograd(op, function, args, kwargs, slots)(
            *[args[slot] for slot in slots])

    if sig is not None:
        try:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            bound_args, bound_kwargs = bound.args, bound.kwargs
        except (TypeError, ValueError) as exc:
            swallowed("torch/_library_dispatch.py _call_with_registered_autograd: bind signature", exc)
            bound_args, bound_kwargs = args, kwargs
    else:
        bound_args, bound_kwargs = args, kwargs
    slots = [i for i, value in enumerate(bound_args)
             if isinstance(value, jt.Var) and value.requires_grad]
    n_pos = len(bound_args)
    kw_slots = [
        (key, n_pos + j)
        for j, (key, value) in enumerate(bound_kwargs.items())
        if isinstance(value, jt.Var) and value.requires_grad
    ]
    if not slots and not kw_slots:
        return function(*args, **kwargs)
    taped = ([bound_args[slot] for slot in slots]
             + [bound_kwargs[key] for key, _ in kw_slots])
    return _LibraryAutograd(
        op, function, bound_args, bound_kwargs, slots, kw_slots)(*taped)


class _LibraryAutograd(jt.Function):
    """One native taped call; configuration is copied into its call context."""

    def __init__(self, op, function, args, kwargs, slots, kw_slots=()):
        self.op, self.function = op, function
        self.args, self.kwargs = args, kwargs
        self.slots, self.kw_slots = slots, kw_slots

    def execute(self, *taped):
        full = list(self.args)
        origins = {}
        n_pos_taped = len(self.slots)
        for slot, value in zip(self.slots, taped[:n_pos_taped]):
            origins[id(value)] = self.args[slot]
            full[slot] = value
        if self.kw_slots:
            full_kwargs = dict(self.kwargs)
            for (key, _), value in zip(self.kw_slots, taped[n_pos_taped:]):
                origins[id(value)] = self.kwargs[key]
                full_kwargs[key] = value
        else:
            full_kwargs = self.kwargs
        self._ctx = _AutogradContext(origins)
        output = self.function(*full, **full_kwargs)
        # A registered backward, rather than the kernel's internal graph,
        # owns differentiation. Under explicit-requires-grad policy a detached
        # forward result stays stopped unless it is enabled before native tape
        # construction. Integer/bool outputs remain non-differentiable.
        # Enable gradients BEFORE setup_context so saving `output` via
        # `ctx.save_for_backward(output)` snapshots the final Var identity.
        from jittor._core.dtypes import dtype_name
        outputs = output if isinstance(output, (tuple, list)) else (output,)
        for value in outputs:
            if isinstance(value, jt.Var) and dtype_name(value.dtype).startswith(
                    ("float", "bfloat", "complex")):
                value.start_grad()
        if self.op._setup_context is not None:
            setup_inputs = (tuple(full) + tuple(full_kwargs.values())
                            if full_kwargs else tuple(full))
            self.op._setup_context(self._ctx, setup_inputs, output)
        return output

    def grad(self, *grads):
        produced = self.op._backward(self._ctx, *grads)
        if not isinstance(produced, (tuple, list)):
            produced = (produced,)
        if not self.kw_slots:
            return tuple(produced[slot] if slot < len(produced) else None
                         for slot in self.slots)
        return tuple(
            produced[idx] if idx < len(produced) else None
            for idx in (*self.slots, *(idx for _, idx in self.kw_slots))
        )
