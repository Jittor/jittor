"""Schema inference and dispatch-key metadata for the Torch operator library."""

import collections.abc
import enum
import inspect
import re
import typing

from ..diagnostics import EXPECTED, swallowed
from ..transaction import (
    TransactionConflict, _call_locked, current_transaction, _MISSING,
)
from ._library_dispatch import _device_type_to_dispatch_key


class Tag(enum.Enum):
    """Operator metadata tags exposed by ``torch.Tag``."""

    core = 0
    cudagraph_unsafe = 1
    data_dependent_output = 2
    dynamic_output_shape = 3
    flexible_layout = 4
    generated = 5
    inplace_view = 6
    maybe_aliasing_or_mutating = 7
    needs_contiguous_strides = 8
    needs_exact_strides = 9
    needs_fixed_stride_order = 10
    nondeterministic_bitwise = 11
    nondeterministic_seeded = 12
    pointwise = 13
    pt2_compliant_tag = 14
    reduction = 15
    view_copy = 16


_DEVICE_DISPATCH_KEYS = {name: _device_type_to_dispatch_key(name)
                         for name in ('cpu', 'cuda', 'default', 'npu', 'privateuseone')}


_EMPTY = inspect.Parameter.empty
_UNKNOWN_MUTATES = "unknown"


def _typing_origin(annotation):
    get_origin = getattr(typing, "get_origin", None)
    if get_origin is not None:
        return get_origin(annotation)
    return getattr(annotation, "__origin__", None)


def _typing_args(annotation):
    get_args = getattr(typing, "get_args", None)
    if get_args is not None:
        return get_args(annotation)
    return getattr(annotation, "__args__", ())


def _evaluate_annotation(annotation, function, torch_module, error):
    if isinstance(annotation, typing.ForwardRef):
        annotation = annotation.__forward_arg__
    if not isinstance(annotation, str):
        return annotation
    localns = {
        "torch": torch_module,
        "Tensor": torch_module.Tensor,
        "device": torch_module.device,
        "dtype": torch_module.dtype,
        "List": typing.List,
        "Optional": typing.Optional,
        "Sequence": typing.Sequence,
        "Tuple": typing.Tuple,
        "Union": typing.Union,
    }
    try:
        return eval(annotation, function.__globals__, localns)
    except EXPECTED as exc:
        swallowed("torch/library.py _evaluate_annotation: return eval(annotation, function.__globals__, localns)", exc)
        error("Unsupported type annotation %s. It is not a type." % annotation)


def _is_union(origin):
    if origin is typing.Union:
        return True
    try:
        import types

        return origin is getattr(types, "UnionType", None)
    except (ImportError, AttributeError):
        return False


def _schema_type(annotation, function, torch_module, error):
    annotation = _evaluate_annotation(annotation, function, torch_module, error)
    tensor_type = torch_module.Tensor
    direct = {
        tensor_type: "Tensor",
        int: "SymInt",
        float: "float",
        bool: "bool",
        str: "str",
        torch_module.dtype: "ScalarType",
        torch_module.device: "Device",
    }
    if annotation in direct:
        return direct[annotation]

    origin = _typing_origin(annotation)
    args = _typing_args(annotation)
    if _is_union(origin):
        number_members = set((int, float, bool))
        non_none = tuple(arg for arg in args if arg is not type(None))
        if set(non_none) == number_members:
            # `Union[int, float, bool, None]` is `Scalar?`, the optional form of
            # the plain Scalar union. torchao annotates quant bounds this way.
            return "Scalar" if len(non_none) == len(args) else "Scalar?"
        if len(non_none) == 1 and len(non_none) != len(args):
            return _schema_type(non_none[0], function, torch_module, error) + "?"
        error("Unsupported type annotation %s." % (annotation,))

    sequence_origins = (
        list,
        typing.List,
        typing.Sequence,
        collections.abc.Sequence,
    )
    if origin in sequence_origins:
        if len(args) != 1:
            error("Unsupported collection type annotation %s." % (annotation,))
        element = _schema_type(args[0], function, torch_module, error)
        if element.endswith("?"):
            return element[:-1] + "?[]"
        return element + "[]"

    # torch 2.11 lets an op take an opaque value type -- a plain python object
    # the graph carries rather than inspects. Serving stacks use one to pass a
    # layer name without baking it in as a constant. Nothing here dispatches on
    # the schema, so the name of the class is description enough; refusing it
    # would only stop the op from being registered at all.
    if isinstance(annotation, type) and _is_opaque_type(annotation, torch_module):
        return "__torch__.torch.classes." + annotation.__name__

    error("Unsupported type annotation %s." % (annotation,))


def _is_opaque_type(annotation, torch_module):
    opaque_base = getattr(torch_module, "_opaque_base", None)
    base = getattr(opaque_base, "OpaqueBase", None)
    if base is None or base is object:
        return False
    try:
        return issubclass(annotation, base)
    except TypeError:
        return False


def _return_schema(annotation, function, torch_module, error):
    annotation = _evaluate_annotation(annotation, function, torch_module, error)
    if annotation is None or annotation is type(None):
        return "()"
    if annotation is _EMPTY:
        error("No return type annotation was provided. Please add one.")

    origin = _typing_origin(annotation)
    if origin not in (tuple, typing.Tuple):
        result = _schema_type(annotation, function, torch_module, error)
        if result not in ("Tensor", "Tensor[]", "SymInt", "float", "bool", "Scalar"):
            error("Return has unsupported type %s." % (annotation,))
        return result

    args = _typing_args(annotation)
    if len(args) == 2 and args[1] is Ellipsis:
        error("Return has unsupported variadic tuple type %s." % (annotation,))
    results = [_return_schema(arg, function, torch_module, error) for arg in args]
    if any(result.startswith("(") for result in results):
        error("Nested tuple returns are not supported.")
    output = ", ".join(results)
    if len(results) == 1:
        output = "(" + output + ")"
    return "(" + output + ")"


def _default_schema(value, torch_module, error):
    if value is None or isinstance(value, (int, float, bool)):
        return str(value)
    # The compatibility dtype intentionally subclasses ``str`` so Jittor's
    # native dtype dispatch accepts it.  Match the semantic type first.
    if isinstance(value, torch_module.dtype):
        return value.name
    if isinstance(value, str):
        return '"%s"' % value
    if isinstance(value, torch_module.device):
        return '"%s"' % value
    error("Unsupported default value type %s." % type(value))


def _infer_schema(function, mutates_args, op_name, torch_module):
    signature = inspect.signature(function)

    def error(what):
        raise ValueError("infer_schema(func): %s Got func with signature %s)" % (what, signature))

    if isinstance(mutates_args, str) and mutates_args != _UNKNOWN_MUTATES:
        raise ValueError("mutates_args must either be a sequence of the names of the arguments that are mutated or the string 'unknown'.")
    if not isinstance(mutates_args, str):
        try:
            mutable_names = set(mutates_args)
        except TypeError:
            raise ValueError("mutates_args must either be a sequence of the names of the arguments that are mutated or the string 'unknown'.")
    else:
        mutable_names = None

    parameters = []
    seen = set()
    keyword_only = False
    for index, (name, parameter) in enumerate(signature.parameters.items()):
        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            error("We do not support positional-only args, varargs, or varkwargs.")
        if parameter.kind == inspect.Parameter.KEYWORD_ONLY and not keyword_only:
            parameters.append("*")
            keyword_only = True
        if parameter.annotation is _EMPTY:
            error("Parameter %s must have a type annotation." % name)

        schema_type = _schema_type(parameter.annotation, function, torch_module, error)
        mutated = (mutates_args == _UNKNOWN_MUTATES and schema_type.startswith("Tensor")) or (
            mutable_names is not None and name in mutable_names
        )
        if mutated:
            if not schema_type.startswith("Tensor"):
                error(
                    "Parameter %s is mutable but only Tensors or collections "
                    "of Tensors can be mutated." % name
                )
            suffix = schema_type[len("Tensor") :]
            schema_type = "Tensor(a%d!)%s" % (index, suffix)

        item = "%s %s" % (schema_type, name)
        if parameter.default is not _EMPTY:
            item += "=" + _default_schema(parameter.default, torch_module, error)
        parameters.append(item)
        seen.add(name)

    if mutable_names is not None:
        missing = mutable_names - seen
        if missing:
            error("%s in mutates_args were not found in the function signature." % sorted(missing))

    result = _return_schema(signature.return_annotation, function, torch_module, error)
    prefix = op_name if op_name is not None else ""
    return "%s(%s) -> %s" % (prefix, ", ".join(parameters), result)


def _install_dispatch_key_surface(torch_c):
    """Give `torch._C` the dispatch-key names libraries import.

    torchvision builds the autocast key set at import time and guards a
    registration with it. Dispatch here is eager and per-operator, so the set
    only has to support construction, union, iteration and membership, and the
    guard is a no-op scope.
    """
    if hasattr(torch_c, "DispatchKeySet"):
        return

    class _DispatchKeyValue:
        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return "DispatchKey.%s" % self.name

        def __hash__(self):
            return hash(("DispatchKey", self.name))

        def __eq__(self, other):
            return isinstance(other, _DispatchKeyValue) and other.name == self.name

    class DispatchKey:
        pass

    for _name in ("CPU", "CUDA", "XPU", "HIP", "MPS", "Meta", "Autograd",
                  "AutogradCPU", "AutogradCUDA", "AutogradXPU", "AutogradOther",
                  "AutocastCPU", "AutocastCUDA", "AutocastXPU", "Autocast",
                  "CompositeExplicitAutograd", "CompositeImplicitAutograd",
                  "BackendSelect", "Python", "FuncTorchBatched", "SparseCPU",
                  "SparseCUDA", "NestedTensorCPU", "NestedTensorCUDA"):
        setattr(DispatchKey, _name, _DispatchKeyValue(_name))

    class DispatchKeySet:
        def __init__(self, *keys):
            flat = []
            for key in keys:
                if isinstance(key, DispatchKeySet):
                    flat.extend(key._keys)
                elif key is not None:
                    flat.append(key)
            object.__setattr__(self, "_keys", tuple(flat))

        def __or__(self, other):
            return DispatchKeySet(*(self._keys + tuple(other._keys)))

        def __ror__(self, other):
            return DispatchKeySet(*(tuple(other._keys) + self._keys))

        def __iter__(self):
            return iter(self._keys)

        def __contains__(self, key):
            return key in self._keys

        def __len__(self):
            return len(self._keys)

        def __bool__(self):
            return bool(self._keys)

        def __hash__(self):
            return hash(self._keys)

        def __repr__(self):
            return "DispatchKeySet(%s)" % ", ".join(repr(k) for k in self._keys)

    class _ExcludeDispatchKeyGuard:
        def __init__(self, keys=None):
            self.keys = keys

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    torch_c.DispatchKey = DispatchKey
    torch_c.DispatchKeySet = DispatchKeySet
    torch_c._ExcludeDispatchKeyGuard = _ExcludeDispatchKeyGuard


_RESERVED_NAMESPACES = frozenset((
    "load_library", "get_or_create", "_base", "_namespaces",
    "_get_or_create_locked", "_getattr_locked",
))
_RESERVED_OPS = frozenset((
    "get_or_create", "_namespace", "_namespaces_dict", "_ops", "_aten_proxies",
    "_packets", "_tx_created", "_get_or_create_locked", "_getattr_locked",
    "_get_aten_proxy_locked", "_get_packet_locked",
))
_RESERVED_OVERLOADS = frozenset((
    "default", "name", "namespace", "tags", "overloads", "overloadpacket",
    "has_kernel_for_dispatch_key", "register_impl", "select_impl",
    "_register_impl_locked", "_select_impl_locked", "_snapshot_call_locked",
    "_overloadpacket_locked", "_namespace", "_namespace_obj", "_lock",
    "_name", "_function", "_overloads", "_packet", "_eager_overloads",
    "_registered_op", "_ns_and_lock", "_overload",
    "_schema", "_tags", "_schema_layers", "_schema_refs",
    "_implementations", "_impl_layers", "_fake_impl", "_fake_layers",
    "_backward", "_setup_context", "_autograd_layers",
    "_overridden_by_integration", "_schema_owner_released", "_is_custom_op",
))
_VALID_DISPATCH_KEYS = frozenset((
    "", "CPU", "CUDA", "PrivateUse1", "XPU", "HIP", "HPU", "MPS", "XLA", "IPU",
    "Meta", "FakeTensor", "Autograd", "AutogradCPU", "AutogradCUDA",
    "AutogradPrivateUse1", "AutogradXPU", "AutogradOther", "Autocast",
    "AutocastCPU", "AutocastCUDA", "AutocastPrivateUse1", "AutocastXPU",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "BackendSelect", "Python", "CatchAll",
    "FuncTorchBatched", "SparseCPU", "SparseCUDA",
    "NestedTensorCPU", "NestedTensorCUDA", "AutogradMeta", "ADInplaceOrView", "Functionalize", "PreDispatch", "PythonDispatcher", "PythonTLSSnapshot", "QuantizedCPU", "QuantizedCUDA",
))
_RET_ELEM_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
    r"(?:\([A-Za-z0-9_!,\s\*\->]+\))?"
    r"(?:\?)?(?:\[[0-9]*\])*(?:\?)?"
    r"(?:\s+[A-Za-z_][A-Za-z0-9_]*)?$"
)


def _is_clean_ident(part):
    return part.isidentifier() and not (part.startswith("__") and part.endswith("__"))


def _validate_library_ident(value, label, *, allow_overload=False, reserved=(),
                            reserved_overloads=()):
    if not isinstance(value, str):
        raise TypeError("%s must be a string" % label)
    if not value or value.strip() != value or "::" in value:
        raise ValueError("invalid %s %r" % (label, value))
    if allow_overload and "." in value:
        if value.count(".") != 1:
            raise ValueError("invalid %s %r" % (label, value))
        base, overload = value.split(".", 1)
        if (not (_is_clean_ident(base) and _is_clean_ident(overload))
                or base in reserved or overload in reserved_overloads):
            raise ValueError("invalid %s %r" % (label, value))
        return value
    if not _is_clean_ident(value) or value in reserved:
        raise ValueError("invalid %s %r" % (label, value))
    return value


def _find_matching_paren(text, open_idx):
    """Find the ')' matching text[open_idx] == '(', respecting quoted string defaults."""
    depth = 0
    quote = None
    escape = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if quote is not None:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _split_top_level_commas(text):
    parts, stack, quote, esc, start = [], [], None, False, 0
    pairs = {")": "(", "]": "[", "}": "{"}
    for i, ch in enumerate(text):
        if quote is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return None
        elif ch == "," and not stack:
            parts.append(text[start:i].strip())
            start = i + 1
    if quote is not None or stack:
        return None
    parts.append(text[start:].strip())
    return parts


def _is_valid_return_annotation(ret):
    if not ret:
        return False
    if ret == "()":
        return True
    if ret.startswith("(") and ret.endswith(")"):
        if _find_matching_paren(ret, 0) != len(ret) - 1:
            return False
        inner = ret[1:-1].strip()
        if not inner:
            return True
        parts = _split_top_level_commas(inner)
        if not parts:
            return False
        return all(bool(p) and bool(_RET_ELEM_RE.fullmatch(p)) for p in parts)
    return bool(_RET_ELEM_RE.fullmatch(ret))


def _validate_fragment_schema(namespace, name, schema):
    if not isinstance(schema, str) or "(" not in schema:
        raise ValueError("operator schema for %r must be a string containing '('" % (name,))
    schema_clean = schema.strip()
    open_idx = schema_clean.find("(")
    head = schema_clean[:open_idx].strip()
    if "::" in head:
        if head.count("::") != 1:
            raise ValueError("invalid qualified schema %r" % (schema,))
        schema_ns, parsed_name = (p.strip() for p in head.split("::", 1))
        if schema_ns != namespace:
            raise ValueError(
                "schema namespace %r does not match fragment namespace %r"
                % (schema_ns, namespace)
            )
        rest_from_name = schema_clean.split("::", 1)[1].lstrip()
    else:
        parsed_name = head
        rest_from_name = schema_clean
    if parsed_name != name:
        raise ValueError("schema name %r does not match entry name %r" % (parsed_name, name))

    close_idx = _find_matching_paren(schema_clean, open_idx)
    if close_idx < 0:
        raise ValueError("unclosed argument list in schema %r" % (schema,))
    args_inner = schema_clean[open_idx + 1:close_idx].strip()
    if args_inner:
        arg_parts = _split_top_level_commas(args_inner)
        if not arg_parts or not all(arg_parts):
            raise ValueError("invalid argument list in schema %r" % (schema,))
    tail = schema_clean[close_idx + 1:].strip()
    if not tail.startswith("->"):
        raise ValueError("operator schema %r must specify '-> <return>'" % (schema,))
    ret = tail[2:].strip()
    if not _is_valid_return_annotation(ret):
        raise ValueError("invalid return annotation in schema %r" % (schema,))
    return rest_from_name


def _validate_fragment_entries(namespace, operators, allow_existing, dispatch_key, conflict_message):
    _validate_library_ident(namespace, "namespace", reserved=_RESERVED_NAMESPACES)
    if not isinstance(allow_existing, bool) or not isinstance(dispatch_key, str):
        raise TypeError("allow_existing must be bool and dispatch_key must be str")
    if dispatch_key != "":
        norm_key = _device_type_to_dispatch_key(dispatch_key)
        if norm_key not in _VALID_DISPATCH_KEYS:
            raise ValueError("invalid dispatch_key %r" % (dispatch_key,))
    if conflict_message is not None and not isinstance(conflict_message, str):
        raise TypeError("conflict_message must be a string or None")
    if isinstance(operators, (str, bytes)):
        raise TypeError("operators must be an iterable of (name, schema, impl) triples")
    validated, seen = [], set()
    for entry in tuple(operators):
        if isinstance(entry, (str, bytes)):
            raise TypeError("each operator entry must be a (name, schema, impl) triple")
        try:
            name, schema, implementation = entry
        except (TypeError, ValueError):
            raise ValueError("each operator entry must be a (name, schema, impl) triple")
        _validate_library_ident(
            name, "operator name", allow_overload=True,
            reserved=_RESERVED_OPS, reserved_overloads=_RESERVED_OVERLOADS,
        )
        if name in seen:
            raise ValueError("duplicate operator %r in fragment" % (name,))
        schema_norm = _validate_fragment_schema(namespace, name, schema)
        if not callable(implementation):
            raise TypeError("operator implementation for %r must be callable" % (name,))
        seen.add(name)
        validated.append((name, schema_norm, implementation))
    return validated


class _OpOverloadPacketProxy:
    """View for ``torch.ops.<ns>.<base>`` when only named overloads exist."""

    def __init__(self, namespace, name, namespace_obj, lock):
        object.__setattr__(self, "_namespace", namespace)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "_namespace_obj", namespace_obj)
        object.__setattr__(self, "_lock", lock)

    def __call__(self, *args, **kwargs):
        ns_obj, lock, base = object.__getattribute__(self, "_namespace_obj"), object.__getattribute__(self, "_lock"), object.__getattribute__(self, "name")
        found = _call_locked(lock, lambda: object.__getattribute__(ns_obj, "_ops").get(base))
        if found is not None: return found(*args, **kwargs)
        raise NotImplementedError("operator %s::%s has no default overload" % (object.__getattribute__(self, "_namespace"), base))

    def __getattr__(self, overload):
        ns_obj, lock, base = object.__getattribute__(self, "_namespace_obj"), object.__getattribute__(self, "_lock"), object.__getattribute__(self, "name")
        full = "%s.%s" % (base, overload)
        found = _call_locked(lock, lambda: object.__getattribute__(ns_obj, "_ops").get(full))
        if found is None and overload == "default":
            found = _call_locked(lock, lambda: object.__getattribute__(ns_obj, "_ops").get(base))
        if found is not None: return found
        raise AttributeError("torch.ops.%s.%s has no overload '%s'" % (object.__getattribute__(self, "_namespace"), base, overload))

    def overloads(self):
        ns_obj, lock, base = object.__getattribute__(self, "_namespace_obj"), object.__getattribute__(self, "_lock"), object.__getattribute__(self, "name")
        prefix = base + "."
        return _call_locked(lock, lambda: sorted(
            "default" if k == base else k[len(prefix):]
            for k in object.__getattribute__(ns_obj, "_ops")
            if k == base or k.startswith(prefix)
        ))

    def __str__(self):
        return "%s.%s" % (
            object.__getattribute__(self, "_namespace"),
            object.__getattribute__(self, "_name"),
        )

    def __repr__(self):
        return "%s.%s" % (object.__getattribute__(self, "_namespace"), object.__getattribute__(self, "name"))


def _prune_empty_namespace(namespaces, name, ns_obj):
    if (namespaces is not None and namespaces.get(name) is ns_obj
            and object.__getattribute__(ns_obj, "_tx_created")
            and not object.__getattribute__(ns_obj, "_ops")
            and not object.__getattribute__(ns_obj, "_aten_proxies")):
        del namespaces[name]


def _op_has_no_handlers(op_obj):
    return (not op_obj._implementations and op_obj._fake_impl is None
            and op_obj._backward is None and op_obj._setup_context is None)


def _prune_empty_op(op_obj):
    ns_obj = object.__getattribute__(op_obj, "_namespace_obj")
    if ns_obj is None:
        return
    ops = object.__getattribute__(ns_obj, "_ops")
    name = object.__getattribute__(op_obj, "name")
    if ops.get(name) is op_obj and _op_has_no_handlers(op_obj) and op_obj._schema is None:
        del ops[name]
    base = name.split(".", 1)[0]
    prefix = base + "."
    if base not in ops and not any(k.startswith(prefix) for k in ops):
        object.__getattribute__(ns_obj, "_packets").pop(base, None)
    namespaces = object.__getattribute__(ns_obj, "_namespaces_dict")
    _prune_empty_namespace(
        namespaces, object.__getattribute__(ns_obj, "_namespace"), ns_obj
    )


def _remove_layer(layers, entry):
    for index in range(len(layers) - 1, -1, -1):
        if layers[index] is entry:
            layers.pop(index)
            return True
    return False


def _record_namespace(namespaces, name, ns_obj):
    """Publish a namespace slot; record undo before mutation and prune when empty."""
    tx = current_transaction()
    if tx is not None:
        object.__setattr__(ns_obj, "_tx_created", True)
        tx.record(
            namespaces, name, _MISSING, ns_obj,
            undo=lambda: _prune_empty_namespace(namespaces, name, ns_obj),
        )
    namespaces[name] = ns_obj


def _record_op_slot(ops, name, op_obj):
    """Publish an operator slot; record undo before mutation and prune when empty."""
    tx = current_transaction()
    if tx is not None:
        tx.record(ops, name, _MISSING, op_obj, undo=lambda: _prune_empty_op(op_obj))
    else:
        ns_obj = object.__getattribute__(op_obj, "_namespace_obj")
        if ns_obj is not None:
            object.__setattr__(ns_obj, "_tx_created", False)
    ops[name] = op_obj


def _record_impl(op_obj, key, function):
    """Publish one dispatch implementation with layered transactional ownership."""
    impls = op_obj._implementations
    impl_layers = op_obj._impl_layers
    old = impls.get(key, _MISSING)
    entry = [function]
    tx = current_transaction()
    if tx is None:
        impl_layers[key], impls[key] = [entry], function
        return
    layers = impl_layers.get(key)
    if layers is None:
        layers = [[old]] if old is not _MISSING else []
    applied = [False]
    cleanup = [False]
    def _undo():
        if applied[0]:
            is_top = impl_layers.get(key) is layers and bool(layers) and layers[-1] is entry and impls.get(key, _MISSING) is function
            if not is_top:
                applied[0], cleanup[0] = (_remove_layer(layers, entry) and False), True
                if not layers and impl_layers.get(key) is layers:
                    impl_layers.pop(key, None)
                _prune_empty_op(op_obj)
                raise TransactionConflict("transaction owner lost %r during rollback" % key)
            if len(layers) > 1:
                impls[key], applied[0], cleanup[0] = layers[-2][0], (layers.pop() is _MISSING), True
            else:
                applied[0], cleanup[0] = ((layers.pop() is _MISSING) or (impls.pop(key, None) is _MISSING)), True
        if cleanup[0]:
            if not layers and impl_layers.get(key) is layers:
                impl_layers.pop(key, None)
            _prune_empty_op(op_obj)
    tx.record(impls, key, old, function, undo=_undo)
    impl_layers[key], impls[key], applied[0] = layers, function, (layers.append(entry) is None)


def _retain_op_schema(op_obj):
    """Share ownership of an existing op schema across transactional fragments."""
    if op_obj._schema is None:
        return
    _record_op_schema(op_obj, op_obj._schema, op_obj._tags)


def _record_op_schema(op_obj, schema_text, tags_tuple):
    """Publish op schema/tags with layered transactional ownership."""
    layers = op_obj._schema_layers
    old_pair = (op_obj._schema, op_obj._tags)
    pair = (schema_text, tags_tuple)
    entry = [pair]
    tx = current_transaction()
    if tx is None:
        op_obj._schema, op_obj._tags, layers[:] = schema_text, tags_tuple, [entry]
        return
    seed = [old_pair] if (not layers and op_obj._schema is not None) else None
    applied = [False]
    cleanup = [False]
    def _undo():
        if applied[0]:
            is_top = (
                bool(layers) and layers[-1] is entry
                and op_obj._schema == schema_text
                and op_obj._tags == tags_tuple
            )
            if is_top:
                if len(layers) > 1:
                    prev_s, prev_t = layers[-2][0]
                    op_obj._schema, op_obj._tags, applied[0], cleanup[0] = prev_s, prev_t, (layers.pop() is _MISSING), True
                else:
                    op_obj._schema, op_obj._tags, applied[0], cleanup[0] = None, (), (layers.pop() is _MISSING), True
            else:
                applied[0], cleanup[0] = (_remove_layer(layers, entry) and False), True
                if op_obj._schema != schema_text or op_obj._tags != tags_tuple:
                    _prune_empty_op(op_obj)
                    raise TransactionConflict("transaction owner lost '_schema' during rollback")
        if cleanup[0]:
            _prune_empty_op(op_obj)
    tx.record(op_obj, "_schema", old_pair, pair, undo=_undo)
    op_obj._schema, op_obj._tags, applied[0] = schema_text, tags_tuple, ((layers.extend((seed, entry)) if seed is not None else layers.append(entry)) is None)


def _set_op_fake_impl(op_obj, fn):
    """Publish a fake handler with layered transactional ownership."""
    layers = op_obj._fake_layers
    old = op_obj._fake_impl
    entry = [fn]
    tx = current_transaction()
    if tx is None:
        op_obj._fake_impl, layers[:] = fn, [entry]
        return
    seed = [old] if (not layers and old is not None) else None
    applied = [False]
    cleanup = [False]
    def _undo():
        if applied[0]:
            is_top = bool(layers) and layers[-1] is entry and op_obj._fake_impl is fn
            if not is_top:
                applied[0], cleanup[0] = (_remove_layer(layers, entry) and False), True
                _prune_empty_op(op_obj)
                raise TransactionConflict("transaction owner lost '_fake_impl' during rollback")
            if len(layers) > 1:
                op_obj._fake_impl, applied[0], cleanup[0] = layers[-2][0], (layers.pop() is _MISSING), True
            else:
                op_obj._fake_impl, applied[0], cleanup[0] = None, (layers.pop() is _MISSING), True
        if cleanup[0]:
            _prune_empty_op(op_obj)
    tx.record(op_obj, "_fake_impl", old, fn, undo=_undo)
    op_obj._fake_impl, applied[0] = fn, ((layers.extend((seed, entry)) if seed is not None else layers.append(entry)) is None)


def _set_op_autograd(op_obj, backward, setup_context):
    """Atomically publish paired (backward, setup_context) with layered ownership."""
    layers = op_obj._autograd_layers
    old_pair = (op_obj._backward, op_obj._setup_context)
    pair = (backward, setup_context)
    entry = [pair]
    tx = current_transaction()
    if tx is None:
        op_obj._backward, op_obj._setup_context, layers[:] = backward, setup_context, [entry]
        return
    seed = [old_pair] if (not layers and (old_pair[0] is not None or old_pair[1] is not None)) else None
    applied = [False]
    cleanup = [False]
    def _undo():
        if applied[0]:
            is_top = (
                bool(layers) and layers[-1] is entry
                and op_obj._backward is backward
                and op_obj._setup_context is setup_context
            )
            if not is_top:
                applied[0], cleanup[0] = (_remove_layer(layers, entry) and False), True
                _prune_empty_op(op_obj)
                raise TransactionConflict("transaction owner lost '_backward' during rollback")
            if len(layers) > 1:
                prev_bw, prev_sc = layers[-2][0]
                op_obj._backward, op_obj._setup_context, applied[0], cleanup[0] = prev_bw, prev_sc, (layers.pop() is _MISSING), True
            else:
                op_obj._backward, op_obj._setup_context, applied[0], cleanup[0] = None, None, (layers.pop() is _MISSING), True
        if cleanup[0]:
            _prune_empty_op(op_obj)
    tx.record(op_obj, "_autograd", old_pair, pair, undo=_undo)
    op_obj._backward, op_obj._setup_context, applied[0] = backward, setup_context, ((layers.extend((seed, entry)) if seed is not None else layers.append(entry)) is None)
