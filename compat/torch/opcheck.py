"""Executable, bounded operator-registration checks.

Schema checking currently accepts dense, nonempty, nonoverlapping strided
Tensors and scalar/optional schema arguments. Unsupported schemas and the
Static CPU FakeTensor checks execute real metadata dispatch. AOT checks fail explicitly. Storage observations use Tensor.data_ptr,
not the compatibility storage wrapper's Python object identity.
"""
import ast
import inspect
import itertools
import re

_DEFAULT_CHECKS = ("test_schema", "test_autograd_registration", "test_faketensor",
                   "test_aot_dispatch_dynamic")
_ALL_CHECKS = ("test_schema", "test_autograd_registration", "test_faketensor",
               "test_aot_dispatch_static", "test_aot_dispatch_dynamic")


class OpCheckError(Exception):
    pass


def _leaves(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _map(value, fn):
    if isinstance(value, dict):
        return {key: _map(item, fn) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_map(item, fn) for item in value)
    if isinstance(value, list):
        return [_map(item, fn) for item in value]
    return fn(value)


def _split(text):
    """Split schema fields without splitting an alias annotation or default."""
    result, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        elif char == "," and depth == 0:
            result.append(text[start:index].strip())
            start = index + 1
    if depth:
        raise NotImplementedError("opcheck: unbalanced schema")
    if text[start:].strip():
        result.append(text[start:].strip())
    return result


_TYPE = re.compile(r"^(Tensor|int|float|bool|str|Scalar|SymInt)(?:\(([a-zA-Z][a-zA-Z0-9_]*)(!)?\)|(!))?(\?)?$")


def _type(text):
    match = _TYPE.fullmatch(text)
    if match is None:
        raise NotImplementedError("opcheck: unsupported schema type " + text)
    kind, alias, annotated_mutable, mutable, optional = match.groups()
    if kind != "Tensor" and (alias or mutable or annotated_mutable):
        raise NotImplementedError("opcheck: aliases require Tensor schema arguments")
    return kind, alias, bool(mutable or annotated_mutable), bool(optional)


def _schema(op):
    return _parse_schema(op._schema)


def _parse_schema(text):
    if not isinstance(text, str):
        raise NotImplementedError("opcheck: operator needs a declared schema")
    match = re.fullmatch(r"[^()]+\((.*)\)\s*->\s*(.*)", text)
    if match is None:
        raise NotImplementedError("opcheck: unsupported operator schema " + text)
    arguments, returns = match.groups()
    parameters, metadata = [], {}
    keyword_only = False
    for field in _split(arguments):
        if field == "*":
            keyword_only = True
            continue
        declaration, equals, default = field.partition("=")
        pieces = declaration.strip().split()
        if len(pieces) != 2:
            raise NotImplementedError("opcheck: unsupported argument " + field)
        type_text, name = pieces
        metadata[name] = _type(type_text)
        value = inspect.Parameter.empty
        if equals:
            try:
                value = ast.literal_eval(default.strip())
            except (ValueError, SyntaxError) as exc:
                raise NotImplementedError("opcheck: unsupported schema default " + default) from exc
        kind = inspect.Parameter.KEYWORD_ONLY if keyword_only else inspect.Parameter.POSITIONAL_OR_KEYWORD
        parameters.append(inspect.Parameter(name, kind, default=value))
    if returns.startswith("(") and returns.endswith(")"):
        returns = returns[1:-1]
    return_types = []
    for item in _split(returns):
        pieces = item.split()
        if len(pieces) > 2:
            raise NotImplementedError("opcheck: unsupported return schema " + item)
        return_types.append(_type(pieces[0]))
    return inspect.Signature(parameters), metadata, return_types


def _validate_value(value, spec, torch):
    kind, _, _, optional = spec
    if value is None and optional:
        return
    expected = {"Tensor": torch.Tensor, "int": int, "SymInt": int,
                "float": (int, float), "Scalar": (bool, int, float, complex),
                "bool": bool, "str": str}[kind]
    if not isinstance(value, expected):
        raise TypeError("opcheck: value does not match schema type " + kind)


def _storage(tensor):
    if tensor.is_meta:
        raise NotImplementedError("opcheck: meta input cannot validate real storage")
    sizes, strides = tuple(tensor.shape), tuple(tensor.stride())
    if tensor.numel() == 0 or any(step < 0 for step in strides):
        raise NotImplementedError("opcheck: empty tensors or negative strides need storage identity support")
    # Reject overlapping/broadcast layouts: copying them cannot preserve the
    # caller's sample without additional alias-aware clone machinery.
    span = 1
    for step, size in sorted(zip(strides, sizes)):
        if size > 1:
            if step < span:
                raise NotImplementedError("opcheck: overlapping tensor layouts are unsupported")
            span += (size - 1) * step
    address = int(tensor.data_ptr())
    if not address:
        raise NotImplementedError("opcheck: nonempty tensor has no observable storage")
    base = address - int(tensor.storage_offset()) * int(tensor.element_size())
    return (str(tensor.device), base), (sizes, strides, base)


def _copy_inputs(args, kwargs, torch):
    def copy(value):
        if not isinstance(value, torch.Tensor):
            return value
        _storage(value)
        with torch.no_grad():
            sizes, strides = tuple(value.shape), tuple(value.stride())
            # Build a real padded/permuted allocation using storage-sharing
            # slice views. Compat empty_strided currently drops the strides.
            order = sorted(range(len(sizes)), key=lambda axis: -strides[axis])
            ordered_strides = [strides[axis] for axis in order]
            if not sizes:
                result = torch.empty((), dtype=value.dtype, device=value.device)
            elif ordered_strides[-1] != 1 or any(
                    left % right for left, right in zip(ordered_strides, ordered_strides[1:])):
                raise NotImplementedError("opcheck: stride pattern needs a general strided allocator")
            else:
                physical = [sizes[order[0]]] + [left // right for left, right in
                                               zip(ordered_strides, ordered_strides[1:])]
                backing = torch.empty(tuple(physical), dtype=value.dtype, device=value.device)
                ordered_sizes = [sizes[axis] for axis in order]
                # Do not introduce a view for a contiguous standalone sample:
                # set_/storage rebinding would otherwise write through our
                # artificial view instead of replacing its allocation.
                result = (backing if physical == ordered_sizes else
                          backing[tuple(slice(0, size) for size in ordered_sizes)])
                if order != list(range(len(sizes))):
                    result = result.permute(*(order.index(axis) for axis in range(len(sizes))))
            result.copy_(value)
        if tuple(result.stride()) != tuple(value.stride()):
            raise NotImplementedError("opcheck: input copy failed to preserve strides")
        result.requires_grad_(value.requires_grad)
        return result
    return _map((args, kwargs), copy)


def _execute_schema_kernel(op, args, kwargs):
    from .library import _schema_audit_observer
    from .python_dispatch import _get_current_dispatch_mode
    if (_get_current_dispatch_mode() is not None or
            _schema_audit_observer.get() is not None):
        raise NotImplementedError("opcheck: schema checking inside another dispatch audit/mode is unsupported")
    entered = False

    def observe(operator):
        nonlocal entered
        if entered or operator is not op:
            raise NotImplementedError(
                "opcheck: nested custom operators require recursive schema checking")
        entered = True

    # Observe the actual registered-kernel boundary independently of mode
    # callbacks (which pop themselves during redispatch). This also catches
    # nested calls reached through a registered aten implementation.
    token = _schema_audit_observer.set(observe)
    try:
        result = op(*args, **kwargs)
        if not entered:
            raise NotImplementedError("opcheck: operator kernel execution was not observed")
        return result
    finally:
        _schema_audit_observer.reset(token)


def _test_schema(op, args, kwargs, torch):
    signature, specs, return_specs = _schema(op)
    # Refuse aliasing samples rather than accidentally remove their aliasing
    # during per-input cloning. A future alias-preserving clone can lift this.
    tensors = [x for x in _leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
    storage_keys = [_storage(x)[0] for x in tensors]
    if len(set(storage_keys)) != len(storage_keys):
        raise NotImplementedError("opcheck: aliased input samples require alias-preserving copies")
    args, kwargs = _copy_inputs(args, kwargs, torch)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    for name, value in bound.arguments.items():
        _validate_value(value, specs[name], torch)
    snapshots = {}
    for name, value in bound.arguments.items():
        if isinstance(value, torch.Tensor):
            # Hold detached values and storage alive across execution; otherwise
            # allocator reuse could obscure a storage replacement.
            metadata = _storage(value)[1]
            saved = value.detach().clone()
            saved.data_ptr()  # force snapshot before a mutating lazy kernel
            storage_owner = value.detach()
            snapshots[name] = (saved, metadata, storage_owner)
    result = _execute_schema_kernel(op, args, kwargs)
    outputs = result if isinstance(result, tuple) else (() if result is None else (result,))
    if len(outputs) != len(return_specs):
        raise RuntimeError("operator returned a different number of values than its schema")
    for output, spec in zip(outputs, return_specs):
        _validate_value(output, spec, torch)
    for name, (saved, metadata, storage_owner) in snapshots.items():
        value = bound.arguments[name]
        changed = _storage(value)[1] != metadata
        if not changed:
            changed = not bool(torch.allclose(saved, value, rtol=1e-5, atol=1e-8, equal_nan=True))
        if changed and not specs[name][2]:
            raise RuntimeError("Argument %s is not defined as mutable but was mutated" % name)
        for index, output in enumerate(outputs):
            if not isinstance(output, torch.Tensor):
                continue
            if _storage(output)[0] == _storage(value)[0]:
                alias = specs[name][1]
                if alias is None or alias != return_specs[index][1]:
                    raise RuntimeError("Argument %s is not defined to alias output but was aliasing" % name)
            if output is value and not specs[name][2]:
                raise RuntimeError("Dispatcher operators cannot directly return immutable input " + name)
    for i, j in itertools.combinations(range(len(outputs)), 2):
        if isinstance(outputs[i], torch.Tensor) and isinstance(outputs[j], torch.Tensor):
            if _storage(outputs[i])[0] == _storage(outputs[j])[0]:
                alias = return_specs[i][1]
                if alias is None or alias != return_specs[j][1]:
                    raise RuntimeError("Outputs %d and %d alias unexpectedly" % (i, j))


def _test_autograd_registration(op, args, kwargs, torch):
    tensors = [x for x in _leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
    if not any(x.requires_grad for x in tensors):
        return  # Matches native safe_autograd_registration_check.
    from .library import _argument_residency
    # This checker is validated for real CPU execution. Use the owned
    # dispatcher's residency contract, not labels (ACL tensors can say npu
    # while the registry routes their native storage through logical cuda).
    for tensor in tensors:
        if tensor._is_meta:
            raise NotImplementedError("opcheck autograd registration: only real CPU residency is supported")
        placement = tensor.placement_backend
        if placement < 0 and tensor.location() not in ("cpu", "device"):
            raise NotImplementedError("opcheck autograd registration: unknown tensor residency")
        if _argument_residency((tensor,), {}) != "cpu":
            raise NotImplementedError("opcheck autograd registration: only real CPU residency is supported")
    backend_key = "AutogradCPU"
    implementations = op._implementations
    if op._backward is not None or any(key in implementations for key in
                                       (backend_key, "Autograd", "CompositeImplicitAutograd")):
        return
    args, kwargs = _copy_inputs(args, kwargs, torch)
    inputs = {id(x) for x in _leaves((args, kwargs))}
    outputs = op(*args, **kwargs)
    if any(isinstance(x, torch.Tensor) and x.requires_grad and id(x) not in inputs
           for x in _leaves(outputs)):
        raise AssertionError("operator produces differentiable outputs without an autograd registration; "
                             "register_autograd or CompositeImplicitAutograd is required")


def _test_faketensor(op, args, kwargs, torch):
    """Compare actual static fake dispatch with real CPU kernel execution.

    Input copies preserve the caller. This check validates output metadata and
    Native's three aggregate alias predicates; schema mutation checking is a
    separate test. Symbolic shapes/AOT and accelerator fakes are not implied.
    """
    from .fake_tensor import FakeTensor, FakeTensorMode, _map, _leaves
    if any(tag in op._tags for tag in (torch.Tag.dynamic_output_shape,
            torch.Tag.data_dependent_output, torch.Tag.inplace_view)):
        raise NotImplementedError("FakeTensor symbolic/data-dependent/inplace-view checks are not implemented")
    real_args, real_kwargs = _copy_inputs(args, kwargs, torch)
    mode = FakeTensorMode()
    fake_args, fake_kwargs = _map((real_args, real_kwargs),
        lambda value: mode.from_tensor(value) if isinstance(value, torch.Tensor) else value)
    with mode:
        fake_result = op(*fake_args, **fake_kwargs)
    real_result = op(*real_args, **real_kwargs)
    real_outputs = list(_leaves(real_result))
    fake_outputs = list(_leaves(fake_result))
    if len(real_outputs) != len(fake_outputs):
        raise AssertionError("FakeTensor and real kernel output leaf counts differ")
    for real, fake in zip(real_outputs, fake_outputs):
        if isinstance(real, torch.Tensor) != isinstance(fake, torch.Tensor):
            raise AssertionError("FakeTensor and real kernel return different Tensor leaf types")
        if not isinstance(real, torch.Tensor):
            continue
        if not isinstance(fake, FakeTensor) or fake.fake_mode is not mode:
            raise AssertionError("fake implementation did not return an owned FakeTensor")
        metadata = ((tuple(real.shape), tuple(fake.shape), "shape"),
                    (real.dtype, fake.dtype, "dtype"),
                    (real.device, fake.device, "device"),
                    (real.storage_offset(), fake.storage_offset(), "storage offset"),
                    (real.requires_grad, fake.requires_grad, "requires_grad"))
        for left, right, name in metadata:
            if left != right:
                raise AssertionError("FakeTensor mismatch in %s: %s != %s" % (name, left, right))
        if real.numel() and any(size > 1 and left != right for size, left, right in
                              zip(real.shape, real.stride(), fake.stride())):
            raise AssertionError("FakeTensor mismatch in significant strides")

    def aliases(outputs, inputs, is_fake):
        outputs = [x for x in outputs if isinstance(x, torch.Tensor)]
        inputs = [x for x in _leaves(inputs) if isinstance(x, torch.Tensor)]
        def key(value):
            return value.untyped_storage()._cdata if is_fake else _storage(value)[0]
        output_keys = [key(x) for x in outputs]
        input_keys = {key(x) for x in inputs}
        return (any(x in input_keys for x in output_keys),
                any(x is y for x in outputs for y in inputs),
                len(set(output_keys)) != len(output_keys))
    real_aliases = aliases(real_outputs, (real_args, real_kwargs), False)
    fake_aliases = aliases(fake_outputs, (fake_args, fake_kwargs), True)
    for name, left, right in zip(("outputs_alias_inputs", "outputs_are_inputs",
                                 "outputs_alias_each_other"), real_aliases, fake_aliases):
        if left != right:
            raise AssertionError("FakeTensor mismatch in " + name)


def opcheck(op, args, kwargs=None, *, test_utils=_DEFAULT_CHECKS,
            raise_exception=True, atol=None, rtol=None):
    """Run supported checks; report each unsupported requested check as failure."""
    import torch
    from .library import CustomOpDef, _RegisteredOp
    if (atol is None) != (rtol is None):
        raise ValueError("opcheck: specify both atol and rtol, or neither")
    if isinstance(op, CustomOpDef):
        op = op._opoverload
    if not isinstance(op, _RegisteredOp):
        raise ValueError("opcheck: expected a registered operator or CustomOpDef")
    if test_utils == "ALL":
        test_utils = _ALL_CHECKS
    elif isinstance(test_utils, str):
        test_utils = (test_utils,)
    if not isinstance(test_utils, (tuple, list)) or not set(test_utils).issubset(_ALL_CHECKS):
        raise ValueError("opcheck: invalid test_utils " + repr(test_utils))
    kwargs = {} if kwargs is None else kwargs
    tests = {"test_schema": _test_schema,
             "test_autograd_registration": _test_autograd_registration,
             "test_faketensor": _test_faketensor}
    results = {}
    for name in test_utils:
        try:
            if name not in tests:
                raise NotImplementedError("opcheck: %s requires symbolic functionalization and dynamic AOT support" % name)
            tests[name](op, args, kwargs, torch)
        except Exception as exc:
            if raise_exception:
                raise OpCheckError("opcheck: %s failed with %s" % (name, exc)) from exc
            results[name] = exc
        else:
            results[name] = "SUCCESS"
    return results
