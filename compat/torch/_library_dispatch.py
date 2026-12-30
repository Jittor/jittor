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


_UNSET = object()


_NATIVE_BINARY_OPS = frozenset((
    "mul", "multiply", "sub", "subtract", "pow", "maximum", "minimum",
    "atan2", "arctan2", "hypot", "floor_divide", "fmod", "logaddexp",
    "bitwise_and", "bitwise_or", "bitwise_xor", "logical_and", "logical_or",
    "logical_xor", "greater", "greater_equal", "less", "less_equal", "matmul",
))
_NATIVE_BINARY_SIG = inspect.Signature((
    inspect.Parameter("input", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    inspect.Parameter("other", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
))
_NATIVE_BMM_SIG = inspect.Signature((
    inspect.Parameter("input", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    inspect.Parameter("mat2", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
))


def _parse_schema_default(rhs):
    import ast as _ast
    val = rhs.strip()
    if val == "None":
        return None
    if val in ("True", "true"):
        return True
    if val in ("False", "false"):
        return False
    try:
        return _ast.literal_eval(val)
    except (SyntaxError, ValueError):
        return None


def _signature_from_schema(schema):
    from .library_metadata import _find_matching_paren, _split_top_level_commas
    if not isinstance(schema, str) or "(" not in schema:
        return None
    open_idx = schema.find("(")
    end = _find_matching_paren(schema, open_idx)
    if end < 0:
        return None
    body = schema[open_idx + 1:end].strip()
    if not body:
        return inspect.Signature(())
    parts = _split_top_level_commas(body)
    if parts is None:
        return None
    params, kwonly = [], False
    for raw in parts:
        if not raw:
            continue
        if raw == "*":
            kwonly = True
            continue
        has_default = "=" in raw
        if has_default:
            left, rhs = raw.split("=", 1)
            left = left.strip()
            default = _parse_schema_default(rhs)
        else:
            left = raw
            default = inspect.Parameter.empty
        tokens = left.split()
        if not tokens:
            return None
        pname = tokens[-1]
        if not pname.isidentifier():
            return None
        kind = (inspect.Parameter.KEYWORD_ONLY if kwonly
                else inspect.Parameter.POSITIONAL_OR_KEYWORD)
        params.append(inspect.Parameter(pname, kind, default=default))
    try:
        return inspect.Signature(params)
    except ValueError:
        return None


def _resolve_sig_info(op, function, schema=_UNSET):
    sig_info = getattr(function, "_jittor_cached_sig_info", None)
    if sig_info is None:
        try:
            sig = inspect.signature(function)
            params = tuple(sig.parameters.values())
            has_var = any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params)
            has_kwonly = any(p.kind == inspect.Parameter.KEYWORD_ONLY for p in params)
            n_pos_params = sum(1 for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
            if n_pos_params == 0 and not has_kwonly and has_var:
                op_key = getattr(function, "_operation_key", None)
                if op_key in _NATIVE_BINARY_OPS:
                    sig, n_pos_params, has_var, has_kwonly = _NATIVE_BINARY_SIG, 2, True, False
                elif op_key == "bmm":
                    sig, n_pos_params, has_var, has_kwonly = _NATIVE_BMM_SIG, 2, True, False
            sig_info = (sig, n_pos_params, has_var, has_kwonly)
        except (TypeError, ValueError):
            sig_info = (None, -1, True, True)
        try:
            function._jittor_cached_sig_info = sig_info
        except (AttributeError, TypeError) as exc:
            swallowed("torch/_library_dispatch.py _call_with_registered_autograd: cache signature", exc)
    sig, n_pos_params, has_var, has_kwonly = sig_info
    if (sig is None or (n_pos_params == 0 and not has_kwonly and has_var)):
        eff_schema = (getattr(op, "_schema", None) if op is not None else None) if schema is _UNSET else schema
        schema_sig = _signature_from_schema(eff_schema) if eff_schema else None
        if schema_sig is not None:
            params = tuple(schema_sig.parameters.values())
            return (
                schema_sig,
                sum(1 for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)),
                False,
                any(p.kind == inspect.Parameter.KEYWORD_ONLY for p in params),
                True,
            )
    return sig, n_pos_params, has_var, has_kwonly, False


def _call_with_registered_autograd(
    op, function, args, kwargs, *, backward=_UNSET, setup_context=_UNSET, schema=_UNSET
):
    """Run the forward inside a jt.Function so the registered backward runs.

    ``register_autograd`` used to write ``op._backward`` and ``op._setup_context``
    and nothing in the tree ever read them again.  A custom operator whose
    forward leaves the tape (any op implemented with numpy, a C++ extension, or
    an explicit stop_grad) therefore produced gradients of exactly zero, with
    no error -- the model trained, and that operator never learned.
    """
    if getattr(jt.flags, "no_grad", 0):
        return function(*args, **kwargs)
    sig, n_pos_params, has_var, has_kwonly, from_schema = _resolve_sig_info(
        op, function, schema=schema
    )
    if not kwargs and not has_var and not has_kwonly and len(args) == n_pos_params:
        slots = [i for i, value in enumerate(args)
                 if isinstance(value, jt.Var) and value.requires_grad]
        if not slots:
            return function(*args, **kwargs)
        return _LibraryAutograd(
            op, function, args, kwargs, slots,
            backward=backward, setup_context=setup_context,
        )(*[args[slot] for slot in slots])

    bound_ok = False
    setup_template = None
    setup_taped_positions = None
    if sig is not None:
        try:
            bound = sig.bind(*args, **kwargs)
            if not from_schema:
                bound.apply_defaults()
            bound_args, bound_kwargs = bound.args, bound.kwargs
            bound_ok = True
        except (TypeError, ValueError) as exc:
            swallowed("torch/_library_dispatch.py _call_with_registered_autograd: bind signature", exc)
            bound_args, bound_kwargs = args, kwargs
    else:
        bound_args, bound_kwargs = args, kwargs
    slots = [i for i, value in enumerate(bound_args)
             if isinstance(value, jt.Var) and value.requires_grad]
    n_pos = len(bound_args)
    if bound_ok and sig is not None:
        param_index = {
            p.name: idx for idx, p in enumerate(sig.parameters.values())
            if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        bound_full = sig.bind(*args, **kwargs)
        bound_full.apply_defaults()
        setup_list = []
        setup_name_pos = {}
        for p in sig.parameters.values():
            if p.kind == inspect.Parameter.VAR_POSITIONAL:
                setup_list.extend(bound_full.arguments.get(p.name, ()))
            elif p.kind == inspect.Parameter.VAR_KEYWORD:
                setup_list.extend(bound_full.arguments.get(p.name, {}).values())
            else:
                setup_name_pos[p.name] = len(setup_list)
                setup_list.append(bound_full.arguments.get(p.name, None))
        setup_template = tuple(setup_list)
    else:
        param_index = {}
        setup_name_pos = {}
    kw_slots = [
        (key, param_index.get(key, n_pos + j))
        for j, (key, value) in enumerate(bound_kwargs.items())
        if isinstance(value, jt.Var) and value.requires_grad
    ]
    if not slots and not kw_slots:
        return function(*args, **kwargs)
    if setup_template is not None:
        setup_taped_positions = (
            list(slots) + [setup_name_pos.get(key) for key, _ in kw_slots]
        )
    taped = ([bound_args[slot] for slot in slots]
             + [bound_kwargs[key] for key, _ in kw_slots])
    return _LibraryAutograd(
        op, function, bound_args, bound_kwargs, slots, kw_slots,
        backward=backward, setup_context=setup_context,
        setup_template=setup_template,
        setup_taped_positions=setup_taped_positions,
    )(*taped)


class _LibraryAutograd(jt.Function):
    """One native taped call; configuration is copied into its call context."""

    def __init__(self, op, function, args, kwargs, slots, kw_slots=(),
                 backward=_UNSET, setup_context=_UNSET,
                 setup_template=None, setup_taped_positions=None):
        self.op, self.function = op, function
        self.args, self.kwargs = args, kwargs
        self.slots, self.kw_slots = slots, kw_slots
        self._backward = op._backward if backward is _UNSET else backward
        self._setup_context = op._setup_context if setup_context is _UNSET else setup_context
        self._setup_template = setup_template
        self._setup_taped_positions = setup_taped_positions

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
        if self._setup_context is not None:
            if self._setup_template is not None and self._setup_taped_positions is not None:
                s_vals = list(self._setup_template)
                for pos, value in zip(self._setup_taped_positions, taped):
                    if pos is not None and pos < len(s_vals):
                        s_vals[pos] = value
                setup_inputs = tuple(s_vals)
            else:
                setup_inputs = (tuple(full) + tuple(full_kwargs.values())
                                if full_kwargs else tuple(full))
            self._setup_context(self._ctx, setup_inputs, output)
        return output

    def grad(self, *grads):
        produced = self._backward(self._ctx, *grads)
        if not isinstance(produced, (tuple, list)):
            produced = (produced,)
        if not self.kw_slots:
            return tuple(produced[slot] if slot < len(produced) else None
                         for slot in self.slots)
        return tuple(
            produced[idx] if idx < len(produced) else None
            for idx in (*self.slots, *(idx for _, idx in self.kw_slots))
        )


def _library_state():
    from .context import get_install_context
    return get_install_context(jt).state["library_api"]


_ATEN_SPECIAL_OPS = frozenset((
    "linear", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "convolution", "embedding", "slice", "select", "index", "alias",
    "_to_copy", "to", "detach", "clone", "contiguous", "copy_",
    "view", "_unsafe_view", "reshape", "t", "transpose",
    "is_pinned", "_pin_memory",
    "_convert_weight_to_int4pack", "_weight_int4pack_mm",
    "_convert_weight_to_int4pack_for_cpu", "_weight_int4pack_mm_for_cpu",
    "_weight_int4pack_mm_with_scales_and_zeros",
))
_ATEN_EAGER_DISPATCH_KEYS = frozenset((
    "CPU", "CUDA", "PrivateUse1", "AutogradPrivateUse1",
    "CompositeExplicitAutograd", "CompositeImplicitAutograd", "Autograd",
))


def _resolve_aten_function(name):
    torch_module = _library_state()["torch_module"]
    fn = getattr(torch_module, name, None)
    return fn if callable(fn) else None


_ATEN_FUNCTIONAL_OPS = frozenset((
    "linear", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "embedding",
))
_ATEN_CONV_NAMES = (
    "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
)
_ATEN_INT4_MM_OPS = frozenset((
    "_weight_int4pack_mm",
    "_weight_int4pack_mm_for_cpu",
    "_weight_int4pack_mm_with_scales_and_zeros",
))
_ATEN_SPECIAL_METHOD_MAP = {
    "alias": "view",
    "_to_copy": "to",
    "to": "to",
    "detach": "detach",
    "clone": "clone",
    "contiguous": "contiguous",
    "copy_": "copy_",
    "view": "reshape",
    "_unsafe_view": "reshape",
    "reshape": "reshape",
    "t": "t",
    "transpose": "transpose",
    "is_pinned": "is_pinned",
    "_pin_memory": "pin_memory",
    "slice": "__getitem__",
    "index": "__getitem__",
}


def _resolve_aten_eager_locked(torch_module, name):
    if name in _ATEN_SPECIAL_OPS:
        fn = None
        if name == "select":
            fn = getattr(torch_module, "select", None)
            if not callable(fn):
                return None
        elif name in _ATEN_FUNCTIONAL_OPS:
            f_mod = getattr(getattr(torch_module, "nn", None), "functional", None)
            fn = getattr(f_mod, name, None) if f_mod is not None else None
            if not callable(fn):
                return None
        elif name == "convolution":
            f_mod = getattr(getattr(torch_module, "nn", None), "functional", None)
            if f_mod is None:
                return None
            fn = {k: getattr(f_mod, k, None) for k in _ATEN_CONV_NAMES}
            if not any(callable(v) for v in fn.values()):
                return None
        elif name in _ATEN_INT4_MM_OPS:
            fn = getattr(torch_module, "matmul", None)
            if not callable(fn):
                return None
        elif name in _ATEN_SPECIAL_METHOD_MAP:
            meth_name = _ATEN_SPECIAL_METHOD_MAP[name]
            tensor_cls = getattr(torch_module, "Tensor", None)
            meth = getattr(tensor_cls, meth_name, None) if tensor_cls is not None else None
            fn = (tensor_cls, meth, getattr(jt.Var, meth_name, None))
        return ("special", torch_module, fn)
    fn = getattr(torch_module, name, None)
    if callable(fn):
        return ("func", torch_module, fn)
    if not name.startswith("_"):
        tensor_cls = getattr(torch_module, "Tensor", None)
        meth = getattr(tensor_cls, name, None) if tensor_cls is not None else None
        if callable(meth):
            return ("method", torch_module, (tensor_cls, meth, getattr(jt.Var, name, None)))
    return None


def _aten_autograd_forward(aten_eager_call, eager_kind, torch_mod, op_name, fn_cap):
    if eager_kind == "func" and callable(fn_cap):
        return fn_cap
    if eager_kind == "special":
        if op_name in _ATEN_CONV_NAMES and callable(fn_cap):
            return fn_cap
        if op_name == "select":
            def _select(input, dim, index):
                return aten_eager_call(torch_mod, op_name, fn_cap, (input, dim, index), {})
            return _select
        if op_name == "linear":
            def _linear(input, weight, bias=None):
                return aten_eager_call(torch_mod, op_name, fn_cap, (input, weight, bias), {})
            return _linear
        if op_name == "embedding":
            def _embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
                return aten_eager_call(
                    torch_mod, op_name, fn_cap,
                    (weight, indices, padding_idx, scale_grad_by_freq, sparse), {},
                )
            return _embedding
        if op_name == "convolution":
            def _convolution(input, weight, bias=None, stride=1, padding=0,
                             dilation=1, transposed=False, output_padding=0, groups=1):
                return aten_eager_call(
                    torch_mod, op_name, fn_cap,
                    (input, weight, bias, stride, padding, dilation, transposed, output_padding, groups), {},
                )
            return _convolution
        if op_name == "slice":
            def _slice(self, dim=0, start=0, end=None, step=1):
                return aten_eager_call(torch_mod, op_name, fn_cap, (self, dim, start, end, step), {})
            return _slice
        if op_name == "transpose":
            def _transpose(self, dim0, dim1):
                return aten_eager_call(torch_mod, op_name, fn_cap, (self, dim0, dim1), {})
            return _transpose
    return lambda *a, **kw: aten_eager_call(torch_mod, op_name, fn_cap, a, kw)


def _lookup_aten_registered(ns, name, overload):
    ops = object.__getattribute__(ns, "_ops")
    full = "%s.%s" % (name, overload)
    if full in ops:
        return ops[full]
    if overload == "default" and name in ops:
        return ops[name]
    return None


def _aten_eager_overloads_locked(name):
    torch_module = _library_state()["torch_module"]
    if _resolve_aten_eager_locked(torch_module, name) is None:
        return []
    if name == "mm":
        return ["default", "out"]
    if name == "_assert_async":
        return ["default", "msg"]
    if name == "slice":
        return ["Tensor"]
    return ["default"]


_ATEN_EAGER_OVERLOAD_OVERRIDES = {
    "mm": frozenset(("default", "out")),
    "_assert_async": frozenset(("default", "msg")),
    "slice": frozenset(("Tensor", "default")),
    "select": frozenset(("int", "default")),
    "transpose": frozenset(("int", "default")),
    "index": frozenset(("Tensor", "default")),
    "to": frozenset(("dtype_layout", "dtype", "device", "other", "default")),
}
_ATEN_STANDARD_EAGER_OVERLOADS = frozenset((
    "default", "Tensor", "Scalar", "out", "int", "dim", "dims", "dim_IntList",
    "dtype_layout", "dtype", "device", "other", "memory_format", "self", "msg",
    "Tensor_mode", "Scalar_mode", "Tensor_Tensor", "Scalar_Tensor", "Tensor_Scalar",
))


def _is_aten_eager_overload(name, overload):
    allowed = _ATEN_EAGER_OVERLOAD_OVERRIDES.get(name, _ATEN_STANDARD_EAGER_OVERLOADS)
    return overload in allowed


def _resolve_aten_eager_overload_locked(torch_module, name, overload):
    if not _is_aten_eager_overload(name, overload):
        return None
    return _resolve_aten_eager_locked(torch_module, name)


def _snapshot_aten_call(ns, name, overload, args, kwargs):
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and reg._implementations:
        selected = reg._select_impl_optional_locked(args, kwargs)
        if selected is not None:
            return ("reg", reg, selected, reg._backward, reg._setup_context, reg._schema, None)
    torch_module = _library_state()["torch_module"]
    eager = _resolve_aten_eager_overload_locked(torch_module, name, overload)
    if eager is None:
        if reg is not None:
            fn, bwd, setup, schema = reg._snapshot_call_locked(args, kwargs)
            return ("reg", reg, fn, bwd, setup, schema, None)
        if not _is_aten_eager_overload(name, overload):
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        return ("eager", None, None, None, None, None, ("none", torch_module, name, None))
    bwd = reg._backward if reg is not None else None
    setup = reg._setup_context if reg is not None else None
    schema = reg._schema if reg is not None else None
    return ("eager", reg, eager[2], bwd, setup, schema, (eager[0], torch_module, name, eager[2]))


def _select_aten_impl(ns, name, overload, args, kwargs):
    from .aten_eager import aten_eager_call
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and reg._implementations:
        selected = reg._select_impl_optional_locked(args, kwargs)
        if selected is not None:
            return selected
    torch_module = _library_state()["torch_module"]
    eager = _resolve_aten_eager_overload_locked(torch_module, name, overload)
    if eager is None:
        if reg is not None:
            return reg._select_impl_locked(args, kwargs)
        raise NotImplementedError(
            "operator aten::%s.%s has no kernel" % (name, overload)
        )
    if eager[0] == "func":
        return eager[2]
    fn_cap = eager[2]
    return _aten_autograd_forward(aten_eager_call, eager[0], torch_module, name, fn_cap)


def _aten_has_kernel_locked(ns, name, overload, k):
    key = _device_type_to_dispatch_key(str(k.name if hasattr(k, "name") else k))
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and key in reg._implementations:
        return True
    torch_module = _library_state()["torch_module"]
    if _resolve_aten_eager_overload_locked(torch_module, name, overload) is None:
        return False
    return key in _ATEN_EAGER_DISPATCH_KEYS


class _AtenOpOverloadProxy:
    """Cached overload identity for ``torch.ops.aten.<name>.<overload>``."""

    def __init__(self, name, overload, function=None, packet=None):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_overload", overload)
        object.__setattr__(self, "_function", function)
        object.__setattr__(self, "_packet", packet)
        object.__setattr__(self, "__name__", "%s.%s" % (name, overload))
        object.__setattr__(self, "__qualname__", "aten.%s.%s" % (name, overload))
        object.__setattr__(self, "__module__", "torch.ops.aten")

    def _ns_and_lock(self):
        packet = object.__getattribute__(self, "_packet")
        if packet is None:
            return None, None
        return (
            object.__getattribute__(packet, "_namespace_obj"),
            object.__getattribute__(packet, "_lock"),
        )

    def _registered_op(self):
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is None or lock is None:
            return None
        from ..transaction import _call_locked
        return _call_locked(
            lock,
            _lookup_aten_registered,
            ns,
            object.__getattribute__(self, "_name"),
            object.__getattribute__(self, "_overload"),
        )

    @property
    def overloadpacket(self):
        packet = object.__getattribute__(self, "_packet")
        if packet is not None:
            ns = object.__getattribute__(packet, "_namespace_obj")
            if ns is not None:
                return getattr(ns, object.__getattribute__(self, "_name"))
        return packet

    def __call__(self, *args, **kwargs):
        from .wrapper_subclass import dispatch_torch_dispatch
        from .aten_eager import aten_eager_call
        handled, result = dispatch_torch_dispatch(self, args, kwargs)
        if handled:
            return result
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            kind, reg, fn, backward, setup_context, schema, extra = _call_locked(
                lock, _snapshot_aten_call, ns, name, overload, args, kwargs
            )
            if kind == "reg":
                if backward is None:
                    return fn(*args, **kwargs)
                return _call_with_registered_autograd(
                    reg, fn, args, kwargs,
                    backward=backward, setup_context=setup_context, schema=schema,
                )
            eager_kind, torch_mod, op_name, fn_cap = extra
            if backward is None:
                return aten_eager_call(torch_mod, op_name, fn_cap, args, kwargs)
            fwd = _aten_autograd_forward(
                aten_eager_call, eager_kind, torch_mod, op_name, fn_cap
            )
            return _call_with_registered_autograd(
                reg, fwd, args, kwargs,
                backward=backward, setup_context=setup_context, schema=schema,
            )
        return aten_eager_call(
            _library_state()["torch_module"],
            name,
            _resolve_aten_function(name),
            args,
            kwargs,
        )

    def select_impl(self, args=(), kwargs=None):
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            return _call_locked(
                lock, _select_aten_impl, ns, name, overload, args, kwargs
            )
        if not _is_aten_eager_overload(name, overload):
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        fn = _resolve_aten_function(name)
        if fn is None:
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        return fn

    @property
    def namespace(self):
        return "aten"

    @property
    def tags(self):
        reg = object.__getattribute__(self, "_registered_op")()
        return reg.tags if reg is not None else ()

    def has_kernel_for_dispatch_key(self, k):
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            return _call_locked(lock, _aten_has_kernel_locked, ns, name, overload, k)
        if not _is_aten_eager_overload(name, overload) or _resolve_aten_function(name) is None:
            return False
        key = str(k.name if hasattr(k, "name") else k)
        return _device_type_to_dispatch_key(key) in _ATEN_EAGER_DISPATCH_KEYS

    def __repr__(self):
        return "torch.ops.aten.%s.%s" % (
            object.__getattribute__(self, "_name"),
            object.__getattribute__(self, "_overload"),
        )


class _AtenOpProxy:
    """A cached ``torch.ops.aten.<name>`` packet with stable overload proxies.

    Libraries reference aten overloads (``aten.linear.default``,
    ``aten.slice.Tensor``) as dictionary keys in subclass ``__torch_dispatch__``
    tables and invoke them directly on inner tensors. Caching both packets and
    per-overload proxies guarantees stable object identity, distinct hashes,
    and consistent ``__torch_dispatch__`` routing across dynamic registrations.
    """

    def __init__(self, name, function=None, namespace_obj=None, lock=None):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_function", function)
        object.__setattr__(self, "_overloads", {})
        object.__setattr__(self, "_namespace_obj", namespace_obj)
        object.__setattr__(self, "_lock", lock)
        object.__setattr__(self, "__name__", str(name))
        object.__setattr__(self, "__qualname__", "aten.%s" % name)
        object.__setattr__(self, "__module__", "torch.ops.aten")

    def __call__(self, *args, **kwargs):
        return self.__getattr__("default")(*args, **kwargs)

    def overloads(self):
        """Return eager and registered overload names without executing the operator.

        The proxy cache also contains names probed by dispatch tables. Such
        lookups do not register kernels or extend the operator schema.
        """
        base = object.__getattribute__(self, "_name")
        ns = object.__getattribute__(self, "_namespace_obj")
        lock = object.__getattribute__(self, "_lock")
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            def _collect():
                names = list(_aten_eager_overloads_locked(base))
                prefix = base + "."
                reg = sorted(
                    "default" if k == base else k[len(prefix):]
                    for k in object.__getattribute__(ns, "_ops")
                    if k == base or k.startswith(prefix)
                )
                for item in reg:
                    if item not in names:
                        names.append(item)
                return names
            return _call_locked(lock, _collect)
        return list(_aten_eager_overloads_locked(base))

    def __getattr__(self, overload):
        if overload.startswith("__") and overload.endswith("__"):
            raise AttributeError(overload)
        overloads = object.__getattribute__(self, "_overloads")
        proxy = overloads.get(overload)
        if proxy is not None:
            return proxy
        name = object.__getattribute__(self, "_name")
        lock = object.__getattribute__(self, "_lock")
        if lock is not None:
            from ..transaction import _call_locked
            return _call_locked(
                lock,
                lambda: overloads.setdefault(
                    overload, _AtenOpOverloadProxy(name, overload, None, self)
                ),
            )
        return overloads.setdefault(
            overload, _AtenOpOverloadProxy(name, overload, None, self)
        )

    def __repr__(self):
        return "torch.ops.aten.%s" % object.__getattribute__(self, "_name")
