"""Eager lowering of declared custom-op mutations to explicit outputs.

This is the bounded dense implementation of ``auto_functionalized``. It is not
an AOT compiler, a FunctionalTensor transform, or a proxy/FakeTensor handler.
Schemas must describe the kernel honestly; ``opcheck(test_schema)`` remains the
separate check for undeclared mutations and aliases.
"""
from .library_schema import _parse_schema, _validate_value


def _contract(op):
    from .library import _RegisteredOp
    if not isinstance(op, _RegisteredOp) or op.namespace in ("aten", "prims"):
        raise NotImplementedError("auto_functionalized requires a registered custom operator")
    signature, specs, returns = _parse_schema(op._schema)
    mutable = tuple(name for name, spec in specs.items() if spec[2])
    if not mutable or any(spec[0] == "SymInt" for spec in specs.values()):
        raise NotImplementedError("auto_functionalized requires static mutable Tensor arguments")
    if any(spec[0] != "Tensor" or spec[1] or spec[2] or spec[3] for spec in returns):
        raise NotImplementedError("auto_functionalized returns must be non-aliasing Tensors or void")
    if "Functionalize" in op._implementations:
        raise NotImplementedError("operator has its own Functionalize kernel")
    return signature, specs, returns, mutable


def can_auto_functionalize(op):
    """Schema eligibility for this bounded eager provider, not AOT support."""
    try:
        _contract(op)
    except (NotImplementedError, TypeError, ValueError):
        return False
    return True


def _geometry(value):
    return (tuple(value.shape), tuple(value.stride()), int(value.storage_offset()),
            value.dtype, str(value.device))


def _check_tensor(value, torch):
    # Subclasses may override metadata/storage or own a dispatch transform.
    if type(value) is not torch.Tensor:
        raise NotImplementedError("auto_functionalized requires ordinary Tensors")
    if value.requires_grad:
        raise NotImplementedError("auto_functionalized supports real tensors without autograd")
    from .tensor_placement import real_tensor_device, storage_pointer
    device = real_tensor_device(value, torch)
    sizes, strides, offset, _, _ = _geometry(value)
    if value.numel() == 0 or offset < 0 or any(x < 0 for x in strides):
        raise NotImplementedError("auto_functionalized empty/negative-stride layouts are unsupported")
    span = 1
    for step, size in sorted(zip(strides, sizes)):
        if size > 1:
            if step < span:
                raise NotImplementedError("auto_functionalized overlapping layouts are unsupported")
            span += (size - 1) * step
    address = storage_pointer(value, torch)
    if not address:
        raise RuntimeError("auto_functionalized nonempty tensor has no storage")
    return (*device, address - offset * int(value.element_size()))


def _clone_preserve_strides(value, torch):
    """Create real padded/permuted storage views; never use gather as an alias."""
    sizes, strides, offset, _, _ = _geometry(value)
    if not sizes:
        if offset:
            raise NotImplementedError("auto_functionalized scalar storage offsets are unsupported")
        result = torch.empty((), dtype=value.dtype, device=value.device)
    else:
        order = sorted(range(len(sizes)), key=lambda axis: -strides[axis])
        steps = [strides[axis] for axis in order]
        if steps[-1] != 1 or any(left % right for left, right in zip(steps, steps[1:])):
            raise NotImplementedError("auto_functionalized layout needs a general strided allocator")
        physical = [sizes[order[0]]] + [left // right for left, right in zip(steps, steps[1:])]
        extent = 1
        for size in physical:
            extent *= size
        # A zero-offset standalone allocation must stay standalone. Turning
        # every dense clone into a slice/reshape adds a write-through view to
        # an opaque mutable kernel and changes its assignment/lowering path.
        # Only a requested nonzero storage offset requires that extra view.
        if offset:
            backing = torch.empty(offset + extent, dtype=value.dtype, device=value.device)
            result = backing[offset:offset + extent].reshape(physical)
        else:
            result = torch.empty(tuple(physical), dtype=value.dtype, device=value.device)
        logical = [sizes[axis] for axis in order]
        if physical != logical:
            result = result[tuple(slice(0, size) for size in logical)]
        if order != list(range(len(sizes))):
            result = result.permute(*(order.index(axis) for axis in range(len(sizes))))
    if _geometry(result) != _geometry(value):
        raise NotImplementedError("auto_functionalized could not preserve exact tensor geometry")
    result.copy_(value)
    from .tensor_placement import real_tensor_device
    if real_tensor_device(result, torch) != real_tensor_device(value, torch):
        raise RuntimeError("auto_functionalized clone changed physical device")
    return result


def auto_functionalized(_mutable_op, _only_clone_these_tensors=None, **kwargs):
    """Execute once on writable clones, return ``(*outputs, *updated_inputs)``.

    Writable arguments follow schema order. A void kernel contributes ``None``
    as the first result, matching Native Torch's dense lowering. Read-only
    arguments retain their identities. Aliased inputs, autograd, composed modes,
    symbolic shapes, Tensor lists and selective reinplacing are refused before
    dispatch. Callers must explicitly consume the updated values; no input
    mutation is committed and no compiled artifact is produced.
    """
    import torch
    from .python_dispatch import _get_current_dispatch_mode
    if _only_clone_these_tensors is not None:
        raise NotImplementedError("auto_functionalized selective reinplacing is unsupported")
    if _get_current_dispatch_mode() is not None:
        raise NotImplementedError("auto_functionalized dispatch modes/FakeTensor/proxy tracing are unsupported")
    signature, specs, returns, mutable = _contract(_mutable_op)
    bound = signature.bind(**kwargs)
    bound.apply_defaults()
    storage = {}
    for name, value in bound.arguments.items():
        _validate_value(value, specs[name], torch)
        if isinstance(value, torch.Tensor):
            storage[name] = _check_tensor(value, torch)
    if len({key[:2] for key in storage.values()}) > 1:
        raise NotImplementedError("auto_functionalized mixed physical devices are unsupported")
    for name in mutable:
        if name in storage and any(other != name and key == storage[name]
                                   for other, key in storage.items()):
            raise NotImplementedError("auto_functionalized aliased inputs need alias-aware functionalization")
    updated = dict(bound.arguments)
    for name in mutable:
        value = updated[name]
        if value is not None:
            updated[name] = _clone_preserve_strides(value, torch)
    before = {name: _geometry(updated[name]) for name in mutable if updated[name] is not None}
    # Dispatcher schemas own positional argument order; Python kernels may use
    # different parameter names (for example schema input versus kernel x).
    call = signature.bind(**updated)
    result = _mutable_op(*call.args, **call.kwargs)
    for name, geometry in before.items():
        if _geometry(updated[name]) != geometry:
            raise RuntimeError("auto_functionalized custom operator changed input metadata: " + name)
        from .tensor_placement import real_tensor_device
        if real_tensor_device(updated[name], torch) != storage[name][:2]:
            raise RuntimeError("auto_functionalized custom operator changed physical device: " + name)
    outputs = result if isinstance(result, tuple) else (result,)
    if not returns:
        if result is not None:
            raise RuntimeError("auto_functionalized void operator returned a value")
    elif len(outputs) != len(returns):
        raise RuntimeError("auto_functionalized return count differs from schema")
    else:
        keys = [_check_tensor(value, torch) for value in updated.values()
                if isinstance(value, torch.Tensor)]
        for value, spec in zip(outputs, returns):
            _validate_value(value, spec, torch)
            key = _check_tensor(value, torch)
            if keys and key[:2] != keys[0][:2]:
                raise RuntimeError("auto_functionalized output changed physical device")
            if key in keys:
                raise RuntimeError("auto_functionalized output aliases an input or output")
            keys.append(key)
    return (*outputs, *(updated[name] for name in mutable))


def install(ctx):
    """Publish the real eager leaf without replacing a foreign module owner."""
    import types
    from ..transaction import active_transaction
    from .fidelity import Fidelity, register_fidelity
    transaction = active_transaction(ctx)
    if transaction is None:
        raise RuntimeError("mutation lowering publication requires an installation transaction")
    modules = ctx.registry.module_map
    parent_name = "torch._higher_order_ops"
    leaf_name = parent_name + ".auto_functionalize"
    parent, leaf = modules.get(parent_name), modules.get(leaf_name)
    if leaf is not None and (not isinstance(leaf, types.ModuleType) or
            vars(leaf).get("auto_functionalized") is not auto_functionalized or
            vars(leaf).get("can_auto_functionalize") is not can_auto_functionalize):
        raise RuntimeError("auto_functionalize leaf is owned by a different module")
    if parent is not None:
        if not isinstance(parent, types.ModuleType):
            raise RuntimeError("higher-order parent is not a module")
        existing = vars(parent).get("auto_functionalize")
        if existing is not None and existing is not leaf:
            raise RuntimeError("auto_functionalize parent attribute has a different owner")
    if leaf is None:
        leaf = types.ModuleType(leaf_name)
        leaf.auto_functionalized = auto_functionalized
        leaf.can_auto_functionalize = can_auto_functionalize
    if parent is None:
        parent = types.ModuleType(parent_name)
        parent.__path__ = []
    elif "__path__" not in vars(parent):
        transaction.mutate_attr(parent, "__path__", [])
    # ModuleRegistry publishes parent attributes too; record those slots before
    # publishing so rollback also restores an already-existing real parent.
    transaction.mutate_attr(ctx.target_namespace, "_higher_order_ops", parent)
    transaction.mutate_attr(parent, "auto_functionalize", leaf)
    published_before = dict(ctx.registry._published)
    if modules.get(parent_name) is None:
        transaction.publish_module(modules, parent_name, parent)
    if modules.get(leaf_name) is None:
        transaction.publish_module(modules, leaf_name, leaf)
    transaction.record_mapping_diffs(ctx.registry._published, published_before)
    register_fidelity(leaf_name + ".auto_functionalized", auto_functionalized,
                      Fidelity.APPROXIMATE,
                      "Real eager custom-op mutation lowering with native placement checks; static nonempty "
                      "nonaliasing tensors without autograd. No proxy, FakeTensor or AOT.")
