"""Device discovery, dispatch-key policy, and autograd bridge for the Torch operator library."""

import inspect
from typing import Any, Optional, Tuple, cast

import jittor as jt
from ..diagnostics import swallowed

# Dispatch keys in PyTorch DispatchKeySet priority order for a real (non-meta)
# tensor of each residency: per-device Autograd and generic Autograd run before
# backend and CompositeExplicitAutograd kernels. "Meta" is deliberately absent
# so real calls never execute shape-only meta kernels.
_CUDA_DISPATCH_ORDER = (
    "AutogradCUDA", "Autograd", "CUDA",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "BackendSelect", "",
)
_CPU_DISPATCH_ORDER = (
    "AutogradCPU", "Autograd", "CPU",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "BackendSelect", "",
)
_NPU_DISPATCH_ORDER = (
    "AutogradPrivateUse1", "Autograd", "PrivateUse1",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "BackendSelect", "",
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
        dev = kwargs.get("device")
        if dev is not None:
            kind = getattr(dev, "type", None)
            if kind is None and isinstance(dev, str):
                kind = dev.split(":", 1)[0].strip().lower()
            if kind == "cpu":
                return "cpu"
            if kind in ("npu", "privateuseone"):
                return "npu"
            if kind == "cuda":
                return "cuda"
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
        if getattr(self.op, "_is_custom_op", False) and getattr(self.op, "_overridden_by_integration", None) is None:
            _check_custom_op_aliasing(self.op, self.function, full, full_kwargs, output)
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


def _select_impl_from_map(impls, residency):
    order = _dispatch_order(residency)
    backend_key = ("PrivateUse1" if residency == "npu" else
                   "CUDA" if residency == "cuda" else "CPU")
    auto_dev_key = "Autograd" + backend_key
    cim_fills_autograd = (
        "CompositeImplicitAutograd" in impls
        and auto_dev_key not in impls
        and backend_key not in impls
        and "CompositeExplicitAutograd" not in impls
        and "CompositeExplicitAutogradNonFunctional" not in impls
    )
    for key in order:
        if cim_fills_autograd and key == "Autograd":
            return impls["CompositeImplicitAutograd"]
        if key in impls:
            return impls[key]
    return None


_VALID_LIBRARY_KINDS = ("DEF", "IMPL", "FRAGMENT")


def _validate_raw_dispatch_key(dispatch_key):
    from .library_metadata import _VALID_DISPATCH_KEYS
    raw = dispatch_key.name if hasattr(dispatch_key, "name") else dispatch_key
    if not isinstance(raw, str):
        raise TypeError("dispatch_key must be a str or DispatchKey, got %s" % type(raw).__name__)
    if raw not in _VALID_DISPATCH_KEYS:
        raise RuntimeError("could not parse dispatch key: %s" % (raw,))
    return raw


def _validate_public_dispatch_key(device_or_key):
    from .library_metadata import _VALID_DISPATCH_KEYS
    raw = device_or_key.name if hasattr(device_or_key, "name") else device_or_key
    if not isinstance(raw, str):
        raise TypeError("dispatch key must be a str, got %s" % type(raw).__name__)
    mapped = _device_type_to_dispatch_key(raw)
    if mapped not in _VALID_DISPATCH_KEYS or mapped == "":
        raise RuntimeError("could not parse dispatch key: %s" % (raw,))
    return mapped


def _validate_library_init(kind, dispatch_key=""):
    kind_str = str(kind)
    if kind_str not in _VALID_LIBRARY_KINDS:
        raise ValueError("Unsupported kind: ", kind)
    dk = _validate_raw_dispatch_key(dispatch_key)
    if dk != "" and kind_str in ("DEF", "FRAGMENT"):
        raise RuntimeError(
            "!dispatch_key_.has_value() INTERNAL ASSERT FAILED: "
            "Library kind %s does not accept a dispatch_key (%s)" % (kind_str, dk)
        )
    return kind_str, dk


def _normalize_and_validate_tags(tags):
    from .library_metadata import Tag
    if isinstance(tags, Tag):
        return (tags,)
    if isinstance(tags, (str, bytes)):
        raise TypeError("define(): incompatible function arguments for tags")
    try:
        tags_tuple = tuple(tags)
    except TypeError:
        raise TypeError("define(): incompatible function arguments for tags")
    for item in tags_tuple:
        if not isinstance(item, Tag):
            raise TypeError(
                "define(): incompatible function arguments: expected Sequence[torch.Tag], got %s"
                % type(item).__name__
            )
    return tags_tuple


def _validate_schema_body(schema_text, *, require_name):
    from .library_metadata import (
        _find_matching_paren, _is_valid_return_annotation, _split_top_level_commas,
    )
    if not isinstance(schema_text, str):
        raise TypeError("schema must be a str")
    s = schema_text.strip()
    open_idx = s.find("(")
    if open_idx < 0:
        raise RuntimeError("Tried to parse a function schema but only the operator name was given")
    head = s[:open_idx].strip()
    if require_name and not head:
        raise RuntimeError("expected ident before '(' in schema %r" % (schema_text,))
    if not require_name and head:
        raise ValueError("expected a qualified operator name and a nameless schema")
    close_idx = _find_matching_paren(s, open_idx)
    if close_idx < 0:
        raise RuntimeError("unclosed argument list in schema %r" % (schema_text,))
    args_inner = s[open_idx + 1:close_idx].strip()
    if args_inner:
        parts = _split_top_level_commas(args_inner)
        if not parts or not all(parts):
            raise RuntimeError("invalid argument list in schema %r" % (schema_text,))
    tail = s[close_idx + 1:].strip()
    if not tail.startswith("->"):
        if not require_name:
            raise ValueError("expected a qualified operator name and a nameless schema")
        raise RuntimeError("expected '->' in schema %r" % (schema_text,))
    ret = tail[2:].strip()
    if not ret:
        raise RuntimeError("expected ident but found 'eof' here: %s" % (schema_text,))
    if not _is_valid_return_annotation(ret):
        raise RuntimeError("invalid return annotation in schema %r" % (schema_text,))
    return s


def _format_recorded_schema(full_schema):
    import re as _re
    return _re.sub(
        r"\b(float\??\s+[A-Za-z_][A-Za-z0-9_]*=-?\d+)\.0(?=\s*[,)])",
        r"\1.",
        full_schema,
    )


def _iter_vars(obj):
    if isinstance(obj, jt.Var):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, jt.Var):
                yield item


def _var_alias_tokens(var):
    tokens = [ ("id", id(var)) ]
    cur = var
    seen = {id(var)}
    while True:
        base = getattr(cur, "_torch_view_base", None)
        if base is None:
            base = getattr(cur, "_base", None)
        if not isinstance(base, jt.Var) or id(base) in seen:
            break
        seen.add(id(base))
        cur = base
    tokens.append(("root", id(cur)))
    if not getattr(var, "is_meta", False):
        sv = var._saved_storage_version()
        if sv and len(sv) >= 2 and sv[1]:
            tokens.append(("storage", int(sv[1])))
    return tokens


def _check_custom_op_aliasing(op, fn, args, kwargs, output):
    out_vars = list(_iter_vars(output))
    if not out_vars:
        return
    input_tokens = set()
    for a in args:
        for v in _iter_vars(a):
            input_tokens.update(_var_alias_tokens(v))
    if kwargs:
        for a in kwargs.values():
            for v in _iter_vars(a):
                input_tokens.update(_var_alias_tokens(v))
    seen_out_tokens = set()
    for out_v in out_vars:
        toks = _var_alias_tokens(out_v)
        if any(t in input_tokens or t in seen_out_tokens for t in toks):
            mod_name = getattr(fn, "__module__", "<unknown>")
            raise RuntimeError(
                "%s (with implementation in <module %r>): The output of this custom "
                "operator (1) must not also be an input to this custom operator and "
                "(2) may not alias any inputs to this custom operator or other returns. "
                "The most common way to trigger this error is if we have y = custom_op(x) "
                "and y and x are the same Tensor. Please instead return a clone of the "
                "Tensor, e.g. custom_op(x) -> x.clone()." % (op.name, mod_name)
            )
        seen_out_tokens.update(toks)


class _UnregisteredCustomOpAutograd(jt.Function):
    """Propagates requires_grad for custom_op without register_autograd and errors on backward."""

    def __init__(self, op, function, args, kwargs):
        self.op = op
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.was_tuple = False

    def execute(self, *taped):
        output = self.function(*self.args, **self.kwargs)
        _check_custom_op_aliasing(self.op, self.function, self.args, self.kwargs, output)
        self.was_tuple = isinstance(output, tuple)
        from jittor._core.dtypes import dtype_name
        outputs = output if isinstance(output, (tuple, list)) else (output,)
        for value in outputs:
            if isinstance(value, jt.Var) and dtype_name(value.dtype).startswith(
                    ("float", "bfloat", "complex")):
                value.start_grad()
        return output

    def grad(self, *grads):
        raise RuntimeError(
            "Trying to backward through %s.%s.default but no autograd formula "
            "was registered. Please use register_autograd to add one."
            % (self.op.namespace, self.op.name)
        )


def _call_custom_op(op, function, args, kwargs):
    if getattr(op, "_overridden_by_integration", None) is not None:
        return function(*args, **kwargs)
    grad_enabled = not getattr(jt.flags, "no_grad", 0)
    if grad_enabled:
        grad_inputs = [v for a in args for v in _iter_vars(a) if v.requires_grad]
        if kwargs:
            grad_inputs.extend(v for a in kwargs.values() for v in _iter_vars(a) if v.requires_grad)
        if grad_inputs:
            runner = _UnregisteredCustomOpAutograd(op, function, args, kwargs)
            res = runner(*grad_inputs)
            if runner.was_tuple and isinstance(res, list):
                return tuple(res)
            return res
    output = function(*args, **kwargs)
    _check_custom_op_aliasing(op, function, args, kwargs, output)
    return output


def _try_base_getattr(base, name):
    from ..diagnostics import swallowed
    try:
        return True, getattr(base, name)
    except AttributeError as exc:
        swallowed("torch/library.py __getattr__: return getattr(base, name)", exc)
        return False, None


def _operator_name(schema_or_name):
    name = str(schema_or_name).split("(", 1)[0]
    if "::" in name:
        _, name = name.split("::", 1)
    return name.strip()


def _integration_custom_op_overrides():
    from ..diagnostics import EXPECTED, swallowed
    try:
        from ..integrations import custom_op_overrides
        return custom_op_overrides()
    except EXPECTED as exc:
        swallowed("torch/library.py _integration_custom_op_overrides: from ..integrations import custom_op_overrides", exc)
        return {}


def _library_state():
    from .context import get_install_context
    return get_install_context(jt).state["library_api"]


from ._library_aten_dispatch import (  # noqa: E402,F401
    _ATEN_CONV_NAMES,
    _ATEN_EAGER_DISPATCH_KEYS,
    _ATEN_EAGER_OVERLOADS,
    _ATEN_FUNCTIONAL_OPS,
    _ATEN_INT4_MM_OPS,
    _ATEN_SPECIAL_METHOD_MAP,
    _ATEN_SPECIAL_OPS,
    _AtenOpOverloadProxy,
    _AtenOpProxy,
    _aten_autograd_forward,
    _aten_eager_overloads_locked,
    _aten_has_kernel_locked,
    _is_aten_eager_overload,
    _lookup_aten_registered,
    _resolve_aten_eager_locked,
    _resolve_aten_eager_overload_locked,
    _resolve_aten_function,
    _select_aten_impl,
    _snapshot_aten_call,
)
