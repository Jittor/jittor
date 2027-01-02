"""Torch tensor indexing ownership."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

def diagonal(input, offset=0, dim1=0, dim2=1):
    """Return Torch's diagonal view over two input dimensions."""
    from operator import index as _index

    offset = _index(offset)
    dim1 = _index(dim1)
    dim2 = _index(dim2)
    rank = int(input.ndim)
    if rank < 2:
        raise RuntimeError("diagonal requires at least 2 dimensions")

    def normalize_dim(dim):
        normalized = dim + rank if dim < 0 else dim
        if normalized < 0 or normalized >= rank:
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                "[%d, %d], but got %d)" % (-rank, rank - 1, dim)
            )
        return normalized

    dim1 = normalize_dim(dim1)
    dim2 = normalize_dim(dim2)
    if dim1 == dim2:
        raise RuntimeError(
            "diagonal dimensions cannot be identical %d, %d" % (dim1, dim2)
        )

    shape = tuple(int(size) for size in input.shape)
    strides = tuple(int(stride) for stride in input.stride())
    if offset >= 0:
        diagonal_size = max(min(shape[dim1], shape[dim2] - offset), 0)
    else:
        diagonal_size = max(min(shape[dim1] + offset, shape[dim2]), 0)

    remaining_dims = [axis for axis in range(rank) if axis not in (dim1, dim2)]
    output_shape = [shape[axis] for axis in remaining_dims]
    output_stride = [strides[axis] for axis in remaining_dims]
    output_shape.append(diagonal_size)
    output_stride.append(strides[dim1] + strides[dim2])

    # Native Torch keeps the input's storage offset for an empty diagonal;
    # offsets affect the first element only when the result has elements.
    storage_offset = int(input.storage_offset())
    if diagonal_size:
        if offset >= 0:
            storage_offset += offset * strides[dim2]
        else:
            storage_offset += (-offset) * strides[dim1]

    return input.as_strided(output_shape, output_stride, storage_offset)


def _validate_masked_scatter(input, mask, source, op_name, inplace=False):
    mask_dt = _jittor_dtype_name(mask.dtype)
    is_cuda = bool(getattr(input, "is_cuda", False)) or bool(getattr(mask, "is_cuda", False))
    allowed = ("bool",) if is_cuda else ("bool", "uint8")
    if mask_dt not in allowed:
        raise RuntimeError(
            f"{op_name}: expected mask dtype to be bool, got {mask_dt}"
        )
    in_dt = _jittor_dtype_name(input.dtype)
    src_dt = _jittor_dtype_name(source.dtype)
    if src_dt != in_dt:
        raise RuntimeError(
            f"{op_name}: expected self and source to have same dtypes but got {in_dt} and {src_dt}"
        )
    s_in = tuple(int(d) for d in input.shape)
    s_mask = tuple(int(d) for d in mask.shape)
    if s_in == s_mask:
        out_shape = s_in
    else:
        res = []
        for i in range(1, max(len(s_in), len(s_mask)) + 1):
            d1 = s_in[-i] if i <= len(s_in) else 1
            d2 = s_mask[-i] if i <= len(s_mask) else 1
            if d1 == d2 or d2 == 1:
                res.append(d1)
            elif d1 == 1:
                res.append(d2)
            else:
                raise RuntimeError(
                    f"{op_name}: mask shape {s_mask} cannot broadcast with input shape {s_in}"
                )
        out_shape = tuple(reversed(res))
    if inplace and out_shape != s_in:
        raise RuntimeError(
            f"{op_name}: expanded size {out_shape} does not match input shape {s_in}"
        )
    return s_in, s_mask, out_shape


def masked_scatter(input, mask, source):
    """Copy ``source`` into the True positions of ``mask``, out of place.

    ``source`` is consumed in row-major order and ``mask`` broadcasts to
    ``input.shape``. Differentiable w.r.t. both operands -- the Qwen-VL path
    scatters vision-tower image_embeds into the text inputs_embeds, and grads
    must reach the ViT. Implemented as gather(source, running-count-of-True)
    then where(mask), avoiding any sliced in-place write (a jittor no-view
    no-op).
    """
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    s_in, s_mask, out_shape = _validate_masked_scatter(
        input, mask, source, "masked_scatter", inplace=False
    )
    b_input = input if s_in == out_shape else input.broadcast(out_shape)
    broadcast_mask = mask if s_mask == out_shape else mask.broadcast(out_shape)
    broadcast_mask = broadcast_mask.bool()
    mask_numel = int(broadcast_mask.numel())
    if mask_numel == 0:
        return b_input.clone()
    src_numel = int(source.numel())
    flat_mask = broadcast_mask.reshape(-1)
    if src_numel < mask_numel:
        # Broadcasting repeats every source mask element equally. Count on
        # the original mask, not the expanded tensor: apart from avoiding a
        # large reduction, this keeps small metadata masks eligible for the
        # existing storage-version guarded scalar read during capture.
        repeats = mask_numel // int(mask.numel())
        selected = int(mask.bool().int32().sum().item()) * repeats
        if selected > src_numel:
            raise RuntimeError(
                "number of elements of source (%d) < number of ones in mask (%d)"
                % (src_numel, selected))
        if selected == 0:
            return b_input.clone()
    # index into source.flatten() for each position = (#True strictly before it)
    picked = flat_mask.int32().cumsum(0) - 1
    # clamp: the out-of-range entries sit where the mask is False and are dropped
    picked = picked.maximum(0).minimum(src_numel - 1)
    gathered = source.reshape(-1)[picked].reshape(out_shape)
    return _owner.jt.ternary(broadcast_mask, gathered, b_input)


def masked_scatter_(input, mask, source):
    """In-place ``masked_scatter``, preserving ``input`` identity and autograd guards."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    from .method_api import _inplace_view_input, _ip
    # Validate dtypes and in-place broadcast restrictions before graph/mask readback.
    _validate_masked_scatter(input, mask, source, "masked_scatter_", inplace=True)
    res = _owner.masked_scatter(_inplace_view_input(input), mask, source)
    return _ip(input, res, preserve_storage=True)


def unfold(input, dimension, size, step):
    """Expose sliding windows by appending the within-window stride."""
    from operator import index
    from importlib import import_module as _import_module

    for pos, (name, arg) in enumerate(zip(("dimension", "size", "step"),
                                          (dimension, size, step)), 1):
        if isinstance(arg, bool):
            raise TypeError(f"unfold(): argument '{name}' (position {pos}) must be int, not bool")
    dimension, size, step = map(index, (dimension, size, step))
    rank = input.ndim
    ndim = max(rank, 1)
    if not -ndim <= dimension < ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {dimension})")
    axis = dimension % ndim
    extent = int(input.shape[axis]) if rank else 1
    if size < 0:
        raise RuntimeError(f"size is {size} but must be >= 0")
    if size > extent:
        raise RuntimeError(f"maximum size for tensor at dimension {axis} is {extent} but size is {size}")
    if step <= 0:
        raise RuntimeError(f"step is {step} but must be > 0")
    if not rank:
        return input.as_strided((size,), (1,))
    _owner = _import_module(__package__)
    count = (extent - size) // step + 1
    out_shape = list(input.shape)
    out_shape[axis] = count
    out_shape.append(size)
    # On ACL, arbitrary strided reindex ("i{axis}*step+i{rank}") has no native
    # kernel and triggers a CPU fallback (e.g. PatchTST). Gather sliding windows
    # on-device via index_select + reshape/permute with exact autograd instead.
    use_acl = bool(getattr(getattr(_owner.jt, "compiler", None), "has_acl", False))
    if (isinstance(input, _owner.jt.Var)
            and (input.placement_backend == 2
                 or input.device.type in ("npu", "acl")
                 or (input.device.type == "cuda" and use_acl))):
        if count <= 0 or size <= 0:
            return input.reshape((-1,))[:0].reshape(out_shape)
        from jittor._core.var import device_scope_like
        jt = _owner.jt
        with device_scope_like(input), jt.no_grad():
            starts = jt.arange(count, dtype="int64").reshape((count, 1)) * int(step)
            offsets = jt.arange(size, dtype="int64").reshape((1, size))
            flat_idx = (starts + offsets).reshape((-1,)).stop_grad()
        gathered = input.index_select(axis, flat_idx)
        mid_shape = list(input.shape[:axis]) + [count, size] + list(input.shape[axis + 1:])
        out = gathered.reshape(mid_shape)
        if axis + 1 < rank:
            perm = list(range(axis + 1)) + list(range(axis + 2, rank + 1)) + [axis + 1]
            out = out.permute(*perm)
        return out
    strides = list(input.stride())
    strides.append(strides[axis])
    strides[axis] *= step
    return input.as_strided(out_shape, strides)


def addcmul(input, tensor1, tensor2, *, value=1, out=None):
    """Return ``input + value * (tensor1 * tensor2)``."""
    res = input + value * (tensor1 * tensor2)
    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        return out.copy_(res)
    return res


def addcdiv(input, tensor1, tensor2, *, value=1, out=None):
    """Return ``input + value * (tensor1 / tensor2)``."""
    res = input + value * (tensor1 / tensor2)
    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        return out.copy_(res)
    return res


_MISSING_SIZE = object()


def broadcast_to(input, size=_MISSING_SIZE, **kwargs):
    """Expand ``input`` to ``size`` without copying, as Torch does."""
    if size is _MISSING_SIZE:
        raise TypeError('broadcast_to() missing 1 required positional arguments: "size"')
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(f"broadcast_to() got an unexpected keyword argument {bad!r}")
    if not isinstance(size, (tuple, list)):
        raise TypeError(
            f"broadcast_to(): argument 'size' (position 2) must be tuple of ints, not {type(size).__name__}"
        )
    return input.expand(size)


def tensor_broadcast_to(self, *size, **kwargs):
    """Expand ``self`` to ``size`` without copying, matching ``Tensor.broadcast_to``."""
    if not size:
        if "size" not in kwargs:
            raise TypeError('broadcast_to() missing 1 required positional arguments: "size"')
        target = kwargs.pop("size")
        if kwargs:
            bad = next(iter(kwargs))
            raise TypeError(f"broadcast_to() got an unexpected keyword argument {bad!r}")
        if not isinstance(target, (tuple, list)):
            raise TypeError(
                f"broadcast_to(): argument 'size' must be tuple of ints, not {type(target).__name__}"
            )
        return self.expand(target)
    if "size" in kwargs:
        raise TypeError("broadcast_to() got multiple values for argument 'size'")
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(f"broadcast_to() got an unexpected keyword argument {bad!r}")
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        return self.expand(size[0])
    return self.expand(size)
