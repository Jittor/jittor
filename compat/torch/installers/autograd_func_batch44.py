"""Small compatibility helpers for the Batch 44 autograd contracts."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name


def validate_grad_assignment(parameter, value, var_type):
    """Validate the public ``Tensor.grad`` assignment boundary."""
    if value is None:
        return
    sparse_frontend = (
        bool(getattr(value, "is_sparse", False))
        and type(value).__module__.startswith("jittor.compat.torch")
    )
    if not isinstance(value, var_type) and not sparse_frontend:
        raise TypeError(
            "assigned grad expected to be a Tensor or None but got grad of type "
            f"{type(value).__name__}"
        )
    pshape = tuple(parameter.shape)
    vshape = tuple(value.shape)
    if pshape != vshape:
        raise RuntimeError(
            f"attempting to assign a gradient of size '{list(vshape)}' to a tensor of size "
            f"'{list(pshape)}'. Please ensure that the gradient and the tensor are the same size"
        )
    if value.dtype != parameter.dtype:
        names = {
            "float32": "Float", "float64": "double", "float16": "Half",
            "bfloat16": "BFloat16", "int8": "char", "uint8": "Byte",
            "int16": "short", "int32": "int", "int64": "long",
            "bool": "Bool", "complex64": "ComplexFloat", "complex128": "ComplexDouble",
        }
        value_name = names.get(_dtype_name(value.dtype), _dtype_name(value.dtype))
        parameter_name = names.get(_dtype_name(parameter.dtype), _dtype_name(parameter.dtype))
        raise RuntimeError(
            f"attempting to assign a gradient with dtype '{value_name}' to a tensor with "
            f"grad_dtype '{parameter_name}'. The gradient must match the tensor's grad_dtype "
            "(defaults to the tensor's dtype). You can set the tensor's grad_dtype "
            "attribute with a specific dtype, or None to allow any dtype. Set grad_dtype "
            "with caution. Diverging the dtypes of a tensor and its gradient may break "
            "downstream systems that assume they match."
        )
    pdev = getattr(parameter, "device", None)
    vdev = getattr(value, "device", None)
    ptype = getattr(pdev, "type", str(pdev).split(":", 1)[0])
    vtype = getattr(vdev, "type", str(vdev).split(":", 1)[0])
    pindex = getattr(pdev, "index", None)
    vindex = getattr(vdev, "index", None)
    if ptype != vtype or (pindex is not None and vindex is not None and pindex != vindex):
        raise RuntimeError(
            f"attempting to assign a gradient with device type '{vtype}' to a tensor with "
            f"device type '{ptype}'"
        )


def functional_call_swap(owner, attr, value):
    """Replace a module registry entry without invoking public ``__setattr__``."""
    for registry_name in ("_parameters", "_buffers", "_modules"):
        registry = getattr(owner, "__dict__", {}).get(registry_name)
        if isinstance(registry, dict) and attr in registry:
            old = registry[attr]
            registry[attr] = value
            return registry, attr, old
    state = getattr(owner, "__dict__", {})
    marker = object()
    old = state.get(attr, marker)
    object.__setattr__(owner, attr, value)
    return state, attr, old


def functional_call_restore(token):
    registry, attr, old = token
    if isinstance(registry, dict):
        registry[attr] = old
        return
    object.__setattr__(registry, attr, old)


def _tree_flatten(value):
    if isinstance(value, dict):
        leaves = []
        children = []
        for key, child in value.items():
            child_leaves, child_spec = _tree_flatten(child)
            leaves.extend(child_leaves)
            children.append((key, child_spec))
        return leaves, ("dict", tuple(children))
    if isinstance(value, tuple):
        leaves = []
        specs = []
        for child in value:
            child_leaves, child_spec = _tree_flatten(child)
            leaves.extend(child_leaves)
            specs.append(child_spec)
        return leaves, ("tuple", tuple(specs))
    if isinstance(value, list):
        leaves = []
        specs = []
        for child in value:
            child_leaves, child_spec = _tree_flatten(child)
            leaves.extend(child_leaves)
            specs.append(child_spec)
        return leaves, ("list", tuple(specs))
    return [value], ("leaf",)


def _tree_unflatten(leaves, spec):
    kind = spec[0]
    if kind == "leaf":
        return leaves[0], leaves[1:]
    if kind == "dict":
        result = {}
        rest = leaves
        for key, child_spec in spec[1]:
            value, rest = _tree_unflatten(rest, child_spec)
            result[key] = value
        return result, rest
    values = []
    rest = leaves
    for child_spec in spec[1]:
        value, rest = _tree_unflatten(rest, child_spec)
        values.append(value)
    return (tuple(values) if kind == "tuple" else values), rest


def _tree_flatten_spec(spec):
    if spec[0] == "leaf":
        return [None]
    children = spec[1]
    result = []
    for child in children:
        result.extend(_tree_flatten_spec(child[1] if spec[0] == "dict" else child))
    return result


def _dims_for_spec(dims, spec):
    if dims is None or isinstance(dims, int):
        return [dims] * len(_tree_flatten_spec(spec))
    kind = spec[0]
    if kind == "dict":
        if not isinstance(dims, dict):
            raise ValueError("vmap: in_dims structure does not match input pytree")
        result = []
        expected = {key for key, _ in spec[1]}
        if set(dims) != expected:
            raise ValueError("vmap: in_dims structure does not match input pytree")
        for key, child_spec in spec[1]:
            result.extend(_dims_for_spec(dims[key], child_spec))
        return result
    if kind in ("tuple", "list"):
        if not isinstance(dims, (tuple, list)) or len(dims) != len(spec[1]):
            raise ValueError("vmap: in_dims structure does not match input pytree")
        result = []
        for child_dims, child_spec in zip(dims, spec[1]):
            result.extend(_dims_for_spec(child_dims, child_spec))
        return result
    raise ValueError("vmap: in_dims structure does not match input pytree")


def flatten_vmap_args(args, in_dims):
    if isinstance(in_dims, int) or in_dims is None:
        top_dims = [in_dims] * len(args)
    elif isinstance(in_dims, (tuple, list)) and len(in_dims) == len(args):
        top_dims = list(in_dims)
    else:
        raise ValueError("vmap: in_dims must be an int, None, or a tuple matching the inputs")
    flat_args = []
    flat_dims = []
    specs = []
    for arg, dims in zip(args, top_dims):
        leaves, spec = _tree_flatten(arg)
        flat_args.extend(leaves)
        flat_dims.extend(_dims_for_spec(dims, spec))
        specs.append(spec)
    return flat_args, flat_dims, specs


def slice_vmap_args(flat_args, flat_dims, specs, index):
    pieces = []
    offset = 0
    for spec in specs:
        count = len(_tree_flatten_spec(spec))
        leaves = []
        for arg, dim in zip(flat_args[offset:offset + count], flat_dims[offset:offset + count]):
            if dim is None:
                leaves.append(arg.copy() if hasattr(arg, "copy") else arg)
            else:
                indices = [slice(None)] * arg.ndim
                indices[dim] = index
                leaves.append(arg[tuple(indices)])
        value, _ = _tree_unflatten(leaves, spec)
        pieces.append(value)
        offset += count
    return pieces


def vmap_batch_size(flat_args, flat_dims):
    found = False
    size = None
    for arg, dim in zip(flat_args, flat_dims):
        if dim is None:
            continue
        found = True
        if not hasattr(arg, "shape") or dim < -arg.ndim or dim >= arg.ndim:
            raise ValueError(
                f"vmap: Got in_dim={dim} for an input with dimensionality "
                f"{getattr(arg, 'ndim', 0)}"
            )
        current = int(arg.shape[dim])
        if size is None:
            size = current
        elif size != current:
            raise ValueError("vmap: all mapped inputs must have the same batch size")
    if not found:
        raise ValueError("vmap: expected `in_dims` to contain at least one mapped input")
    return size


def func_grad_core(f, argnums, has_aux, want_value, jt_module):
    def wrapped(*args, **kwargs):
        single = isinstance(argnums, int)
        nums = (argnums,) if single else tuple(argnums)
        call_args = list(args)
        with jt_module.enable_grad():
            inputs = []
            for idx in nums:
                value = call_args[idx]
                if hasattr(value, "is_stop_grad") and value.is_stop_grad():
                    value = value.clone()
                    value.start_grad()
                call_args[idx] = value
                inputs.append(value)
            out = f(*call_args, **kwargs)
            aux = None
            if has_aux:
                out, aux = out
            if not isinstance(out, jt_module.Var) or out.numel() != 1:
                raise RuntimeError(
                    "grad_and_value(f)(*args): Expected f(*args) to return a scalar Tensor, "
                    f"got tensor with {getattr(out, 'ndim', 'unknown')} dims. Maybe you wanted "
                    "to use the vjp or jacrev APIs instead?"
                )
            grads = jt_module.grad(out, inputs)
        result = grads[0] if single else tuple(grads)
        if want_value:
            return result, ((out, aux) if has_aux else out)
        return (result, aux) if has_aux else result
    return wrapped


def jacrev(f, argnums=0, has_aux=False, chunk_size=None, jt_module=None):
    if chunk_size is not None and (not isinstance(chunk_size, int) or chunk_size <= 0):
        raise ValueError("jacrev: `chunk_size` should be greater than 0.")
    def wrapped(*args, **kwargs):
        single = isinstance(argnums, int) and not isinstance(argnums, bool)
        if single:
            nums = (argnums,)
        elif isinstance(argnums, tuple) and all(isinstance(index, int) and not isinstance(index, bool) for index in argnums):
            nums = tuple(argnums)
        else:
            raise RuntimeError(f"argnums must be int or Tuple[int, ...], got: {type(argnums)}")
        if len(set(nums)) != len(nums):
            raise RuntimeError(f"argnums elements must be unique, got {argnums}")
        if any(index < 0 or index >= len(args) for index in nums):
            bad = next(index for index in nums if index < 0 or index >= len(args))
            raise RuntimeError(f"Got argnum={bad}, but only {len(args)} positional inputs")
        call_args = list(args)
        with jt_module.enable_grad():
            inputs = []
            for idx in nums:
                value = call_args[idx]
                if hasattr(value, "is_stop_grad") and value.is_stop_grad():
                    value = value.clone()
                    value.start_grad()
                call_args[idx] = value
                inputs.append(value)
            result = f(*call_args, **kwargs)
            aux = None
            if has_aux:
                result, aux = result
            output_leaves, output_spec = _tree_flatten(result)
            jacobians = []
            for value in inputs:
                pieces = []
                for output in output_leaves:
                    flat = output.reshape(-1)
                    rows = [jt_module.grad(flat[i], [value])[0].reshape(-1)
                            for i in range(int(flat.shape[0]))]
                    pieces.append(jt_module.stack(rows, dim=0).reshape(
                        list(output.shape) + list(value.shape)))
                jacobian, _ = _tree_unflatten(pieces, output_spec)
                jacobians.append(jacobian)
        result = jacobians[0] if single else tuple(jacobians)
        return (result, aux) if has_aux else result
    return wrapped



def func_vjp(f, primals, has_aux, jt_module):
    """Return primal outputs and a reusable reverse-mode pullback."""
    call_args = list(primals)
    with jt_module.enable_grad():
        inputs = []
        for index, value in enumerate(call_args):
            if hasattr(value, "is_stop_grad") and value.is_stop_grad():
                value = value.clone()
                value.start_grad()
            call_args[index] = value
            inputs.append(value)
        result = f(*call_args)
        aux = None
        if has_aux:
            result, aux = result
        output_leaves, output_spec = _tree_flatten(result)

    def pullback(cotangents):
        cotangent_leaves, cotangent_spec = _tree_flatten(cotangents)
        if cotangent_spec != output_spec:
            raise RuntimeError(
                "Expected pytree structure of cotangents to be the same as pytree "
                "structure of outputs to the function."
            )
        loss = None
        for output, cotangent in zip(output_leaves, cotangent_leaves):
            term = (output * cotangent).sum()
            loss = term if loss is None else loss + term
        return tuple(jt_module.grad(loss, inputs))

    return (result, pullback, aux) if has_aux else (result, pullback)


def higher_order_scan(combine_fn, init, xs, dim=0, reverse=False):
    """Eager inclusive scan matching the public higher-order-op contract."""
    leaves, spec = _tree_flatten(xs)
    if not leaves:
        raise ValueError("xs must contain at least one tensor")
    rank = leaves[0].ndim
    axis = dim + rank if dim < 0 else dim
    if axis < 0 or axis >= rank:
        raise ValueError("dim must refer to a dimension of xs")
    moved = [leaf.movedim(axis, 0) for leaf in leaves]
    order = range(int(moved[0].shape[0]) - 1, -1, -1) if reverse else range(int(moved[0].shape[0]))
    carry = init
    outputs = []
    for index in order:
        item, _ = _tree_unflatten([leaf[index] for leaf in moved], spec)
        carry, output = combine_fn(carry, item)
        outputs.append(output)
    if reverse:
        outputs.reverse()
    output_leaves, output_spec = _tree_flatten(outputs[0]) if outputs else ([], spec)
    stacked = []
    for leaf_index in range(len(output_leaves)):
        values = [_tree_flatten(output)[0][leaf_index] for output in outputs]
        stacked.append(jt.stack(values, dim=0).movedim(0, axis))
    ys, _ = _tree_unflatten(stacked, output_spec)
    return carry, ys
