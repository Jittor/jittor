"""Shared-memory transport and deepcopy helpers for Torch frontend tensors."""

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

#: Attributes a runtime notes on a tensor -- the weight version a convolution
#: has seen, see `jittor/nn/backends/cudnn.py` -- which a pickle or a copy of
#: the tensor must not carry.
_RUNTIME_CACHES = ("_jittor_conv_filter",)

# A shared-memory tensor keeps the OS mapping alive on its Python holder.  The
# handle itself is deliberately not pickled; a spawned process reopens the
# mapping by name in rebuild_shared_tensor.
_SHARED_MEMORY_HANDLE = "_torch_shared_memory_handle"
_SHARED_MEMORY_SPEC = "_torch_shared_memory_spec"


def _python_state(value):
    state = value.__dict__.copy()
    for name in _RUNTIME_CACHES:
        state.pop(name, None)
    state.pop(_SHARED_MEMORY_HANDLE, None)
    return state


def shared_memory_owner(value):
    """Find the mapping retained by a shared tensor or a derived view."""
    seen = set()
    while value is not None and id(value) not in seen:
        seen.add(id(value))
        if getattr(value, _SHARED_MEMORY_SPEC, None) is not None:
            return value
        owner = getattr(value, "_torch_shared_memory_view_owner", None)
        value = owner if owner is not None else value._view_base_object()
    return None


def _shared_numpy_dtype(dtype):
    import numpy as np
    return {
        "bool": np.bool_, "uint8": np.uint8, "int8": np.int8,
        "uint16": np.uint16, "int16": np.int16,
        "uint32": np.uint32, "int32": np.int32,
        "uint64": np.uint64, "int64": np.int64,
        "float16": np.float16, "float32": np.float32,
        "float64": np.float64, "complex64": np.complex64,
        "complex128": np.complex128,
    }.get(dtype)


def _tensor_from_shared_memory(tensor_type, name, shape, dtype):
    """Open name and make a CPU Var that aliases its bytes without a copy."""
    import numpy as np
    from multiprocessing import shared_memory

    backend = tensor_type._frontend_backend
    np_dtype = _shared_numpy_dtype(dtype)
    raw_dtype = np.uint16 if dtype == "bfloat16" else np_dtype
    if raw_dtype is None:
        raise TypeError("share_memory_ does not support dtype %s" % dtype)
    handle = shared_memory.SharedMemory(name=name)
    array = np.ndarray(tuple(shape), dtype=raw_dtype, buffer=handle.buf)
    # reuse_array makes ArrayOp retain the ndarray allocation instead of
    # copying it.  Disable the usual 64->32 narrowing and force host placement:
    # both are required for the reopened Var to address the exact shared bytes.
    with backend.flag_scope(use_cuda=0, reuse_array=1,
                            auto_convert_64_to_32=0):
        value = backend.array(array)
        if dtype == "bfloat16":
            value = backend.reinterpret_view(value, tuple(shape), "bfloat16")
    value = tensor_type(value).detach()
    setattr(value, _SHARED_MEMORY_HANDLE, handle)
    setattr(value, _SHARED_MEMORY_SPEC,
            (name, tuple(int(s) for s in shape), dtype))
    return value


def share_tensor_memory(value):
    """Share an independent CPU tensor before creating views or aliases.

    Shared base tensors and full detached aliases support spawn transport.
    Derived views must be recreated in the child from the shared base.
    """
    if getattr(value, _SHARED_MEMORY_SPEC, None) is not None:
        return value
    if bool(getattr(value, "is_cuda", False)):
        # Matches Torch's no-op for CUDA; this does not provide CUDA IPC.
        return value

    if value._is_view() or value._has_storage_aliases():
        raise NotImplementedError(
            "share_memory_ requires an independent CPU tensor; "
            "call it before creating views or detached aliases")

    import numpy as np
    from multiprocessing import shared_memory

    dtype = _jittor_dtype_name(value.dtype)
    np_dtype = _shared_numpy_dtype(dtype)
    raw_dtype = np.uint16 if dtype == "bfloat16" else np_dtype
    if raw_dtype is None:
        raise TypeError("share_memory_ does not support dtype %s" % dtype)
    shape = tuple(int(s) for s in value.shape)
    nbytes = int(value.numel()) * np.dtype(raw_dtype).itemsize
    # SharedMemory refuses size=0.  A one-byte mapping still correctly backs a
    # zero-element ndarray and has no observable tensor element.
    handle = shared_memory.SharedMemory(create=True, size=max(1, nbytes))
    shared_array = np.ndarray(shape, dtype=raw_dtype, buffer=handle.buf)
    source = np.asarray(value.numpy())
    if dtype == "bfloat16":
        # Jittor exports bfloat16 through float32.  Preserve the high 16 bits
        # that form the actual bfloat16 storage representation.
        shared_array[...] = (source.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    else:
        shared_array[...] = source.astype(raw_dtype, copy=False)

    shared = _tensor_from_shared_memory(type(value), handle.name, shape, dtype)
    # Keep the creating handle as the owner.  The temporary opener is no longer
    # needed once its ndarray-backed Var has retained the mapping.
    opener = getattr(shared, _SHARED_MEMORY_HANDLE)
    handles = (handle, opener)
    setattr(shared, _SHARED_MEMORY_HANDLE, handles)

    target = getattr(value, "_torch_data_owner", None)
    if target is None:
        target = value
    target._update(shared, logical_write=False)
    spec = (handle.name, shape, dtype)
    setattr(target, _SHARED_MEMORY_HANDLE, handles)
    setattr(target, _SHARED_MEMORY_SPEC, spec)
    setattr(value, _SHARED_MEMORY_HANDLE, handles)
    setattr(value, _SHARED_MEMORY_SPEC, spec)
    return value


def _deepcopy_tensor_impl(value, memo, rebuild_tensor_fn):
    if not value.is_leaf:
        raise RuntimeError(
            "Only Tensors created explicitly by the user (graph leaves) "
            "support the deepcopy protocol at the moment")
    from copy import deepcopy
    from .tensor_object_state import TensorObjectState, get_tensor_object_state
    if value._is_meta:
        # PyTorch clones storage-free leaves with preserve_format. Keep dense
        # permutations, but pack gaps in sliced views instead of serializing them.
        from .tensor_layout import resolve_meta_strides
        data = tuple(value.shape)
        strides = resolve_meta_strides(data, value.stride())
        device = "meta"
    else:
        data, strides, device = value.numpy(), None, str(value.device)
    result = rebuild_tensor_fn(
        type(value), data, _jittor_dtype_name(value.dtype),
        value.requires_grad, device, strides)
    memo[id(value)] = result
    state = _python_state(value)
    original_state = get_tensor_object_state(value)
    state.pop("_torch_object_state", None)
    result.__dict__.update(deepcopy(state, memo))
    if original_state is None:
        return result
    # The copy owns new storage; a `.data` alias must not point back to `value`.
    copied = TensorObjectState()
    self_owner = original_state.data_owner is value
    copied.data_owner = result if self_owner else None
    copied.data_path = (deepcopy(original_state.data_path, memo)
                        if self_owner else ())
    copied.grad = deepcopy(original_state.grad, memo)
    copied.scalar_marker = original_state.scalar_marker
    copied.force_cpu = original_state.force_cpu
    copied.force_cuda = original_state.force_cuda
    copied.retains_grad = original_state.retains_grad
    copied.rms_norm_unit_weight = (
        result if original_state.rms_norm_unit_weight is value
        else deepcopy(original_state.rms_norm_unit_weight, memo))
    result.__dict__["_torch_object_state"] = copied
    return result
