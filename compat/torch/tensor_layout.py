"""Storage order for Torch memory formats."""

import jittor as jt

_FORMAT_REGISTRY = {}
_FORMAT_SEALED = False


def _unpickle_memory_format(name):
    return _FORMAT_REGISTRY[name]


class memory_format:
    """Singleton memory-format token matching ``torch.memory_format``."""

    __module__ = "torch"
    __slots__ = ("_name",)

    def __new__(cls, *args, **kwargs):
        if _FORMAT_SEALED or cls is not memory_format or len(args) != 1 or kwargs:
            raise TypeError("cannot create 'torch.memory_format' instances")
        name = args[0]
        inst = object.__new__(cls)
        object.__setattr__(inst, "_name", name)
        _FORMAT_REGISTRY[name] = inst
        return inst

    def __setattr__(self, key, value):
        raise AttributeError("'torch.memory_format' object attribute is read-only")

    def __repr__(self):
        return "torch." + self._name

    __str__ = __repr__

    def __eq__(self, other):
        if type(other) is memory_format:
            return self is other
        return False

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(("torch.memory_format", self._name))

    def __reduce__(self):
        return (_unpickle_memory_format, (self._name,))


CONTIGUOUS_FORMAT = memory_format("contiguous_format")
PRESERVE_FORMAT = memory_format("preserve_format")
CHANNELS_LAST = memory_format("channels_last")
CHANNELS_LAST_3D = memory_format("channels_last_3d")
LEGACY_CONTIGUOUS_FORMAT = CONTIGUOUS_FORMAT
_FORMAT_SEALED = True

memory_format.contiguous_format = CONTIGUOUS_FORMAT
memory_format.preserve_format = PRESERVE_FORMAT
memory_format.channels_last = CHANNELS_LAST
memory_format.channels_last_3d = CHANNELS_LAST_3D
memory_format.legacy_contiguous_format = LEGACY_CONTIGUOUS_FORMAT

_TO_NHWC = (0, 2, 3, 1)
_FROM_NHWC = (0, 3, 1, 2)
_TO_NDHWC = (0, 2, 3, 4, 1)
_FROM_NDHWC = (0, 4, 1, 2, 3)


def coerce_memory_format(value):
    """Map an internal string or public singleton to a ``memory_format`` object."""
    if value is None or type(value) is memory_format:
        return value
    if isinstance(value, str):
        key = value[6:] if value.startswith("torch.") else value
        if key == "legacy_contiguous_format":
            return CONTIGUOUS_FORMAT
        if key in _FORMAT_REGISTRY:
            return _FORMAT_REGISTRY[key]
    raise TypeError(
        f"argument 'memory_format' must be torch.memory_format, not {type(value).__name__}"
    )


def _require_4d(shape):
    if len(shape) != 4:
        raise RuntimeError("required rank 4 tensor to use channels_last format")


def _require_5d(shape):
    if len(shape) != 5:
        raise RuntimeError("required rank 5 tensor to use channels_last_3d format")


def is_channels_last(tensor):
    shape = tuple(tensor.shape)
    if len(shape) != 4:
        return False
    layout = getattr(tensor, "_jittor_torch_meta_layout", None)
    strides = layout[0] if layout is not None else tensor._storage_strides()
    if 0 in shape and strides[1] == 0:
        return False
    expected = 1
    for axis in reversed(_TO_NHWC):
        size = shape[axis]
        if size != 1 and strides[axis] != expected:
            return False
        expected *= size
    return True


def is_channels_last_3d(tensor):
    shape = tuple(tensor.shape)
    if len(shape) != 5:
        return False
    layout = getattr(tensor, "_jittor_torch_meta_layout", None)
    strides = layout[0] if layout is not None else tensor._storage_strides()
    if 0 in shape and strides[1] == 0:
        return False
    expected = 1
    for axis in reversed(_TO_NDHWC):
        size = shape[axis]
        if size != 1 and strides[axis] != expected:
            return False
        expected *= size
    return True


def suggests_channels_last(tensor, fmt):
    """Whether a layout-aware conversion can retain this tensor's strides."""
    shape = tuple(tensor.shape)
    order = _TO_NDHWC if fmt is CHANNELS_LAST_3D else _TO_NHWC
    if len(shape) != len(order) or 0 in shape:
        return False
    strides = tensor._storage_strides()
    channel_stride = strides[1]
    if channel_stride == 0:
        return False
    minimum = 0
    for axis in reversed(order):
        if strides[axis] < minimum or (axis == 0 and minimum == channel_stride):
            return False
        minimum = strides[axis] * shape[axis]
    return True


def copy_channels_last(tensor):
    _require_4d(tensor.shape)
    physical = tensor._storage_permute(_TO_NHWC)
    copied = jt.Var.copy(physical, False)
    return copied._storage_permute(_FROM_NHWC)


def copy_channels_last_3d(tensor):
    _require_5d(tensor.shape)
    physical = tensor._storage_permute(_TO_NDHWC)
    copied = jt.Var.copy(physical, False)
    return copied._storage_permute(_FROM_NDHWC)


def empty_channels_last(*dimensions, dtype="float32"):
    shape = dimensions
    if len(shape) == 1 and isinstance(shape[0], (tuple, list, jt.NanoVector)):
        shape = shape[0]
    _require_4d(shape)
    physical = jt.empty(tuple(shape[axis] for axis in _TO_NHWC), dtype=dtype)
    return physical._storage_permute(_FROM_NHWC)


def empty_channels_last_3d(*dimensions, dtype="float32"):
    shape = dimensions
    if len(shape) == 1 and isinstance(shape[0], (tuple, list, jt.NanoVector)):
        shape = shape[0]
    _require_5d(shape)
    physical = jt.empty(tuple(shape[axis] for axis in _TO_NDHWC), dtype=dtype)
    return physical._storage_permute(_FROM_NDHWC)


_META_DIFF_DTYPES = frozenset((
    "float16", "bfloat16", "float32", "float64", "complex64", "complex128",
))


def contiguous_strides(shape):
    """Return canonical row-major strides for ``shape``."""
    ndim = len(shape)
    if ndim == 0:
        return ()
    out = [1] * ndim
    cur = 1
    for i in range(ndim - 1, -1, -1):
        out[i] = cur
        cur *= max(int(shape[i]), 1)
    return tuple(out)


def channels_last_strides(shape):
    """Return 4D NHWC strides matching PyTorch's ``channels_last`` format."""
    _require_4d(shape)
    out = [0, 0, 0, 0]
    cur = 1
    for axis in (1, 3, 2, 0):
        out[axis] = cur
        cur *= int(shape[axis])
    return tuple(out)


def channels_last_3d_strides(shape):
    """Return 5D NDHWC strides matching PyTorch's ``channels_last_3d`` format."""
    _require_5d(shape)
    out = [0, 0, 0, 0, 0]
    cur = 1
    for axis in (1, 4, 3, 2, 0):
        out[axis] = cur
        cur *= int(shape[axis])
    return tuple(out)


def _is_contiguous_for_order(shape, strides, order):
    if 0 in shape:
        return True
    expected = 1
    for d in order:
        sz = int(shape[d])
        if sz != 1:
            if int(strides[d]) != expected:
                return False
            expected *= sz
    return True


def infer_dense_strides(shape, src_strides):
    """Compute dense non-overlapping strides matching PyTorch's preserve_format."""
    ndim = len(shape)
    if ndim == 0:
        return ()
    if (0 in shape or src_strides is None or len(src_strides) != ndim
            or any(int(s) < 0 for s in src_strides)):
        return contiguous_strides(shape)
    is_contig = _is_contiguous_for_order(shape, src_strides, range(ndim - 1, -1, -1))
    is_cl4 = (ndim == 4) and _is_contiguous_for_order(shape, src_strides, (1, 3, 2, 0))
    is_cl5 = (ndim == 5) and _is_contiguous_for_order(shape, src_strides, (1, 4, 3, 2, 0))
    if is_contig and not is_cl4 and not is_cl5:
        return contiguous_strides(shape)
    if is_cl4 and not is_contig:
        return channels_last_strides(shape)
    if is_cl5 and not is_contig:
        return channels_last_3d_strides(shape)
    perm = list(range(ndim - 1, -1, -1))

    def _should_swap(d0, d1):
        s0, s1 = int(src_strides[d0]), int(src_strides[d1])
        if s0 == 0 or s1 == 0:
            return 0
        if s0 < s1:
            return -1
        if s0 > s1:
            return 1
        return 1 if int(shape[d0]) > int(shape[d1]) else 0

    for i in range(1, ndim):
        dim1 = i
        for dim0 in range(i - 1, -1, -1):
            cmp = _should_swap(perm[dim0], perm[dim1])
            if cmp > 0:
                perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
                dim1 = dim0
            elif cmp < 0:
                break
    out = [0] * ndim
    cur = 1
    for d in perm:
        out[d] = cur
        cur *= max(int(shape[d]), 1)
    return tuple(out)


def resolve_meta_strides(shape, src_strides=None, memory_format=None):
    """Resolve target element strides for a meta tensor layout request."""
    fmt = PRESERVE_FORMAT if memory_format is None else memory_format
    if fmt is CONTIGUOUS_FORMAT:
        return contiguous_strides(shape)
    if fmt is CHANNELS_LAST:
        return channels_last_strides(shape)
    if fmt is CHANNELS_LAST_3D:
        return channels_last_3d_strides(shape)
    if fmt is PRESERVE_FORMAT:
        if src_strides is None:
            return contiguous_strides(shape)
        return infer_dense_strides(shape, src_strides)
    raise NotImplementedError(
        "meta tensor memory_format supports preserve_format, "
        "contiguous_format, channels_last and channels_last_3d"
    )


def validate_meta_requires_grad(dtype_name, requires_grad):
    if requires_grad and dtype_name not in _META_DIFF_DTYPES:
        raise RuntimeError(
            "Only Tensors of floating point and complex dtype can require gradients"
        )


def make_meta_tensor(shape, dtype_name, strides=None, requires_grad=False):
    """Construct a storage-free leaf meta Var with validated shape, dtype and strides."""
    validate_meta_requires_grad(dtype_name, bool(requires_grad))
    shape_tuple = tuple(int(d) for d in shape)
    if any(d < 0 for d in shape_tuple):
        raise RuntimeError("meta tensor dimensions must be nonnegative integers")
    factory = getattr(jt.core, "meta_empty", None)
    if factory is None:
        raise RuntimeError("genuine meta tensors require a matching Jittor Core with meta_empty")
    stride_arg = []
    if strides is not None:
        stride_tuple = tuple(int(s) for s in strides)
        if stride_tuple != contiguous_strides(shape_tuple):
            stride_arg = list(stride_tuple)
    value = factory(list(shape_tuple), dtype_name, stride_arg) if stride_arg else factory(list(shape_tuple), dtype_name)
    value.requires_grad_(bool(requires_grad))
    if not shape_tuple:
        value._torch_0d = True
    return value
