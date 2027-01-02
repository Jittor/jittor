"""Stable Torch Tensor method implementations; install only binds these objects."""
from importlib import import_module
from collections.abc import Sequence
import warnings
import contextlib
import operator
from jittor.ops.tensor_protocol import __contains__ as _native_contains
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from ...frontend import check_meta_binary_devices as _check_meta_binary_devices
from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack
from ...context import get_install_context
from ...tensor_object_state import TensorObjectState as _TensorObjectState
from ...tensor_layout import (
    CHANNELS_LAST, CHANNELS_LAST_3D, CONTIGUOUS_FORMAT, PRESERVE_FORMAT,
    coerce_memory_format, copy_channels_last, copy_channels_last_3d,
    is_channels_last, is_channels_last_3d, memory_format as _MemoryFormat,
    suggests_channels_last,
)
from ...amp import _autocast_state, _preserve_autocast_arithmetic, _cuda_autocast_fp32_input
from ...types import _argument_type_name, _dtype_arg
from ...types import _PYTHON_SCALAR_DTYPES, _make_cpu_resident, _make_cuda_resident, _normalize_device_arg, _var_is_cpu_resident
from ....stub_policy import degraded as _degraded, unimplemented as _unimplemented
from ..core import _has_wide_unsigned_operand, _promote_pair, _WIDE_UNSIGNED_DTYPES
from . import interleaved_rope
from .overlap import _assign_overlap_indices, _ordered_view_update
from .arithmetic import _half_scalar_product, _scaled_add_operands

_owner = import_module(__package__)
_NativeVar = _owner.jt.Var
_ASSIGNMENT_TYPES = (_NativeVar, int, float, complex)
from jittor._runtime.graph_replay import (
    _capture_state as _GRAPH_REPLAY_STATE,
    capture_barrier_entry_id as _CAPTURE_BARRIER_ENTRY_ID,
)
from jittor._runtime.host_cache import (
    _HOST_TAGS as _JT_HOST_TAGS,
    _capture_allows_host_eval as _capture_allows_host_eval,
    read_host_scalar as _read_host_scalar,
    tag_lazy_host_expr as _tag_lazy_host_expr,
    try_host_nonzero_1d_bool as _try_host_nonzero_1d_bool,
    try_host_scalar_binary as _try_host_scalar_binary,
)
from jittor.backends.cuda.kernels.indexing.index_add_cuda import (
    try_fast_advanced_getitem_cuda as _try_fast_advanced_getitem_cuda,
)
from jittor._runtime import step_capture as _step_capture
_CUDA_FAST_COPY = getattr(_owner.jt.core, "_cuda_fast_copy", None)
_CUDA_FAST_EMPTY = (
    None if _owner.jt.compiler.has_rocm
    else getattr(_owner.jt.core, "_cuda_fast_empty", None)
)
_CUDA_FAST_ZEROS = (
    None if _owner.jt.compiler.has_rocm
    else getattr(_owner.jt.core, "_cuda_fast_zeros", None)
)
_PIN_HOST_TENSOR = getattr(_owner.jt.core, "_pin_host_tensor", None)
_IS_PINNED_HOST_VAR = getattr(_owner.jt.core, "_is_pinned_host_var", None)
_CUDA_FAST_INPLACE_ADD = getattr(_owner.jt.core, "_cuda_fast_inplace_add", None)
_CUDA_FAST_INPLACE_MUL_SCALAR = getattr(_owner.jt.core, "_cuda_fast_inplace_mul_scalar", None)
_CUDA_FAST_INPLACE_DIV_SCALAR = getattr(_owner.jt.core, "_cuda_fast_inplace_div_scalar", None)
_CUDA_COMPUTE_WAIT_USER_STREAM = getattr(
    _owner.jt.core, "_cuda_compute_stream_wait_user_stream", None)
_CUDA_RECORD_VAR_STREAM = getattr(
    _owner.jt.core, "_cuda_record_var_stream", None)
_PLAIN_DATA_METADATA = getattr(_owner.jt.core, "_plain_data_metadata", None)

_DTYPE_BYTES = {
    "float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
    "int64": 8, "int32": 4, "int16": 2, "int8": 1, "uint8": 1,
    "uint16": 2, "uint32": 4, "uint64": 8, "bool": 1,
    "float8_e4m3fn": 1, "float8_e5m2": 1,
    "complex64": 8, "complex128": 16,
}


_FP_DTYPES = {"float16", "float32", "float64", "bfloat16",
              "float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2",
              "float8_e5m2fnuz", "float8_e8m0fnu", "float4_e2m1fn_x2"}


_DTYPE_TO_TYPENAME = {
    "float32": "torch.FloatTensor", "float64": "torch.DoubleTensor",
    "float16": "torch.HalfTensor", "bfloat16": "torch.BFloat16Tensor",
    "int64": "torch.LongTensor", "int32": "torch.IntTensor",
    "int16": "torch.ShortTensor", "int8": "torch.CharTensor",
    "uint8": "torch.ByteTensor", "bool": "torch.BoolTensor",
    "complex64": "torch.ComplexFloatTensor",
    "complex128": "torch.ComplexDoubleTensor",
}


_TYPENAME_TO_DTYPE = {v: k for k, v in _DTYPE_TO_TYPENAME.items()}


_TYPENAME_TO_DTYPE.update({v.replace("torch.", "torch.cuda."): k
                           for k, v in _DTYPE_TO_TYPENAME.items()})


def _dtype_get(self):
    # Every `.dtype` read on a frontend tensor lands here -- kernel selection,
    # promotion and each `supports` check ask it, about 5000 times in one SD1.5
    # UNet step -- so it reads what it needs from the tensor's own type, where
    # the installer put it, instead of resolving the install context each time.
    cls = type(self)
    name = str(cls._frontend_native_dtype.__get__(self, cls))
    return cls._frontend_dtype_objects.get(name, name)


_INTERNAL_NUMPY_EXPORT_DEPTH = [0]


@contextlib.contextmanager
def _internal_numpy_export_scope():
    _INTERNAL_NUMPY_EXPORT_DEPTH[0] += 1
    try:
        yield
    finally:
        _INTERNAL_NUMPY_EXPORT_DEPTH[0] -= 1


def _internal_host_numpy(self):
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _native_numpy = _native["_native_numpy"]
    src = self
    if (not getattr(src, "is_finished", True)
            and getattr(src, "_pending_host_copy", False)
            and not src._is_view()
            and src._producer_op() == "device_copy"):
        inputs = src._inputs()
        if len(inputs) == 1:
            orig = inputs[0]
            if (orig._storage_is_contiguous() and tuple(orig.shape) == tuple(src.shape)
                    and orig.dtype == src.dtype):
                src = orig
    out = _native_numpy(src.detach())
    if (self.ndim == 0 or getattr(self, "_torch_0d", False)) and getattr(out, "size", 0) == 1:
        return out.reshape(())
    return out


def _numpy_data_value(value):
    if isinstance(value, _NativeVar):
        return _internal_host_numpy(value)
    if isinstance(value, tuple):
        return tuple(_numpy_data_value(item) for item in value)
    if isinstance(value, list):
        return [_numpy_data_value(item) for item in value]
    return value


def _write_data_owner_numpy(view, value, slices):
    _context = get_install_context(_owner.jt)
    Var = _context.state["Var"]
    _native = _context.state["tensor_native_api"]
    _native_data_descriptor = _native['_native_data_descriptor']
    owner = getattr(view, "_torch_data_owner", None)
    if not isinstance(owner, _NativeVar) or _native_data_descriptor is None:
        return False
    target = _native_data_descriptor.__get__(owner, Var)
    for index in getattr(view, "_torch_data_path", ()):
        target = target[_numpy_data_value(index)]
    if not getattr(getattr(target, "flags", None), "writeable", True):
        return _assign_data_owner(view, value, (slices,))
    if _jittor_dtype_name(owner.dtype) == "bfloat16":
        # Native DataView exposes bfloat16 storage as uint16. Assign the
        # converted tensor's bits, not the float values returned by numpy().
        source = value if isinstance(value, _NativeVar) else _owner.jt.array(value)
        source = source.to("cpu").cast("bfloat16")
        payload = _native_data_descriptor.__get__(source, Var)
        if payload.size == 1:
            payload = payload.reshape(())[()]
    else:
        payload = _numpy_data_value(value)
    target[_numpy_data_value(slices)] = payload
    return True


def _is_basic_data_index(index):
    if isinstance(index, tuple):
        return all(_is_basic_data_index(item) for item in index)
    if index is None or index is Ellipsis or isinstance(index, slice):
        return True
    return isinstance(index, _owner.numbers.Integral) and not isinstance(
        index, (bool, _owner.np.bool_)
    )


def _data_owner_uses_device(owner):
    if owner.placement_backend >= 0:
        return owner.placement_backend != 0
    try:
        location = owner.location()
    except _owner.EXPECTED as exc:
        _owner.swallowed("torch/installers/tensor.py _data_owner_uses_device: location = owner.location()", exc)
        location = None
    if location == "device":
        return True
    if location == "cpu":
        return False
    return bool(
        _owner.jt.flags.use_cuda or getattr(getattr(_owner.jt, "compiler", None), "has_acl", 0)
    )


def _restore_trainable_state(value, was_trainable):
    if was_trainable and value.is_stop_grad():
        value.start_grad()
    elif not was_trainable and not value.is_stop_grad():
        value.stop_grad()


def _assign_data_owner(view, value, extra_path=()):
    """Write a detached ``.data`` alias back without leaving the device."""
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _orig_getitem = _native['_orig_getitem']

    owner = getattr(view, "_torch_data_owner", None)
    if not isinstance(owner, _NativeVar):
        return False

    view_path = getattr(view, "_torch_data_path", ())
    path = view_path + tuple(extra_path)
    bases = []
    target = owner
    for index in path:
        bases.append((target, index))
        target = _orig_getitem(target, index)

    updated = value if isinstance(value, _NativeVar) else _owner.jt.array(value)
    # A basic .data slice write follows the parameter's placement. Weight
    # loaders often supply CPU checkpoint tensors to accelerator parameters.
    if _var_is_cpu_resident(updated) and _data_owner_uses_device(owner):
        updated = _make_cuda_resident(updated, device=owner.device)
    if updated.numel() == 1 and target.numel() != 1:
        updated = updated.broadcast(target.shape)
    for base, index in reversed(bases):
        updated = base.setitem(index, updated)

    # `requires_grad`, not the stop-grad bit: `requires_grad_(False)` need not
    # set it, and reading the bit alone unfroze a frozen tensor on assignment.
    owner_was_trainable = bool(owner.requires_grad)
    with _owner.jt.no_grad():
        if not _copy_detached_storage(owner, updated):
            owner.assign(updated)
    _restore_trainable_state(owner, owner_was_trainable)

    # A retained ``data = parameter.data`` alias observes its own mutation,
    # just like a Torch tensor sharing the parameter storage.
    view_updated = updated
    for index in view_path:
        view_updated = _orig_getitem(view_updated, index)
    view_was_trainable = not view.is_stop_grad()
    # The detached data alias must not share its requires-grad bit with
    # the newly assigned owner Var. Native assignment preserves that bit
    # by setting it on the RHS, so give the alias its own detached node.
    view.assign(view_updated.detach())
    _restore_trainable_state(view, view_was_trainable)
    return True


def _set_data_owner(view, slices, value):
    owner = getattr(view, "_torch_data_owner", None)
    if not isinstance(owner, _NativeVar):
        return False
    if (_data_owner_uses_device(owner)
            or _jittor_dtype_name(owner.dtype) == "bfloat16"):
        # A BF16 owner cannot be updated through its NumPy DataView on either
        # CPU or device: NumPy has no native BF16 scalar, so assigning a float
        # source there stores the converted integer bits as a BF16 value (for
        # example 11 becomes about 1e-39). Device owners likewise need native
        # placement-aware assignment. Native setitem applies the destination
        # dtype conversion and supports the normalized advanced indices.
        return _assign_data_owner(view, value, (slices,))
    # Native Jittor exposes ``Var.data`` as a shared NumPy DataView. Keep
    # that exact CPU behavior so writes made after a sync remain visible to
    # already-materialized outputs which share the same storage.
    return _write_data_owner_numpy(view, value, slices)


_ACL_NORM_IDX_FN = None


def _try_captured_indexed_store(self, slices, value):
    if not isinstance(value, _NativeVar):
        return False
    capturing = _owner.jt.core._state_capture_active()
    if not capturing:
        rocm_eager = _owner.jt.flags.no_grad and getattr(_owner.jt.compiler, 'has_rocm', False)
        acl_eager = (
            self.placement_backend == 2
            and (
                _owner.jt.flags.no_grad
                or (self.is_stop_grad() and value.is_stop_grad())
            )
        )
        if not (rocm_eager or acl_eager):
            return False
    if getattr(self, '_torch_data_owner', None) is not None:
        return False
    parts = slices if isinstance(slices, tuple) else (slices,)
    if len(parts) > self.ndim:
        return False
    indices, axes = [], []
    for axis, part in enumerate(parts):
        if isinstance(part, _NativeVar):
            indices.append(part)
            axes.append(axis)
        elif not (isinstance(part, slice) and part == slice(None)):
            return False
    if not indices:
        return False
    if self.placement_backend == 2:
        if len(indices) != 1:
            return False
        if not self._storage_is_contiguous() or int(self._storage_offset()) != 0:
            return False
        idx0 = indices[0]
        if (idx0.ndim != 1 or int(idx0.shape[0]) == 0
                or _jittor_dtype_name(idx0.dtype) not in ("int32", "int64")):
            return False
        axis0 = axes[0]
        dim_size = int(self.shape[axis0])
        if dim_size <= 0 or value.dtype != self.dtype:
            return False
        expected_shape = list(self.shape)
        expected_shape[axis0] = int(idx0.shape[0])
        if list(value.shape) != expected_shape:
            return False
        if not capturing and self._mem_ptr_now:
            _owner.jt.graph_replay_barrier("an in-place storage update requires step capture")
        global _ACL_NORM_IDX_FN
        if _ACL_NORM_IDX_FN is None:
            from jittor.backends.acl.kernels.ops.setitem_op import (
                normalize_acl_single_axis_index as _ACL_NORM_IDX_FN,
            )
        with _owner.jt.no_grad():
            if not value._storage_is_contiguous():
                value = value.contiguous()
            # This storage fast path runs before generic setitem aligns indices.
            idx0 = _align_advanced_index(self, idx0)
            if not idx0._storage_is_contiguous():
                idx0 = idx0.contiguous()
            norm_idx = _ACL_NORM_IDX_FN(idx0, dim_size)
            return self._try_indexed_storage_write(value, [norm_idx], axes)
    return self._try_indexed_storage_write(value, indices, axes)


def _strip_assignment_leading_axes(value, region_rank):
    while value.ndim > region_rank and value.shape[0] == 1:
        value = value.squeeze(0)
    return value


def _try_scalar_slice_fill(self, slices, value):
    if (not (_owner.jt.flags.no_grad or self.is_stop_grad())
            or not _owner.jt.flags.use_cuda
            or not _owner.jt.has_cuda
            or isinstance(value, _NativeVar)
            or not isinstance(value, (int, float, bool))):
        return False
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > (1 << 53):
        return False
    if getattr(self, '_torch_data_owner', None) is not None:
        return False
    shape = self.shape
    ndim = len(shape)
    if ndim < 1 or ndim > 8:
        return False
    parts = slices if isinstance(slices, tuple) else (slices,)
    if len(parts) > ndim:
        return False
    starts, lens, steps = [], [], []
    for axis, part in enumerate(parts):
        dim_size = int(shape[axis])
        if isinstance(part, slice):
            if (part.start is not None
                    and not (isinstance(part.start, int) and not isinstance(part.start, bool))):
                return False
            if (part.stop is not None
                    and not (isinstance(part.stop, int) and not isinstance(part.stop, bool))):
                return False
            step = 1 if part.step is None else part.step
            if not isinstance(step, int) or isinstance(step, bool) or step < 1:
                return False
            start, stop, step = part.indices(dim_size)
            length = (stop - start + step - 1) // step if stop > start else 0
            starts.append(start)
            lens.append(length)
            steps.append(step)
        elif isinstance(part, int) and not isinstance(part, bool):
            idx = part + dim_size if part < 0 else part
            if idx < 0 or idx >= dim_size:
                return False
            starts.append(idx)
            lens.append(1)
            steps.append(1)
        else:
            return False
    for axis in range(len(parts), ndim):
        starts.append(0)
        lens.append(int(shape[axis]))
        steps.append(1)
    if self._mem_ptr_now and not _owner.jt.core._state_capture_active():
        _owner.jt.graph_replay_barrier("an in-place storage update requires step capture")
    return self._try_slice_fill_write(starts, lens, steps, float(value))


def _basic_assignment_rank(index, ndim):
    """Region rank for an already normalized tuple, or -1 for the general path."""
    rank = ndim
    ellipsis = False
    for part in index:
        if type(part) is int:
            rank -= 1
        elif part is Ellipsis and not ellipsis:
            ellipsis = True
        elif type(part) is slice:
            if any(
                _is_custom_index_atom(b) or (isinstance(b, _NativeVar) and getattr(b, "_is_meta", False))
                for b in (part.step, part.start, part.stop)
            ):
                return -1
        else:
            return -1
    if len(index) - ellipsis > ndim:
        return -1
    return rank


def _overlapping_view(tensor):
    if (tensor._storage_is_contiguous() or not tensor._storage_view_is_physical()
            or getattr(tensor, "_is_meta", False)):
        return False
    from ..core import _has_internal_overlap
    return _has_internal_overlap(tuple(tensor.shape), tensor.stride())


def _maybe_overlapping_view(tensor):
    """Avoid the layout walk for ordinary contiguous in-place destinations."""
    if tensor.is_contiguous():
        return False
    return _overlapping_view(tensor)


def _expanded_write_error():
    raise RuntimeError(
        "unsupported operation: more than one element of the written-to tensor "
        "refers to a single memory location. Please clone() the tensor before "
        "performing the operation.")


def _overlap_span(self):
    shape, strides = tuple(self.shape), self.stride()
    span = 1 + sum((n - 1) * st for n, st in zip(shape, strides))
    return self.as_strided((span,), (1,)), _strided_index(shape, strides, 0)


def _write_overlapping_view(self, value, *, mask=None, fill=False, accumulate=False):
    """Index the allocation directly so untouched aliases cannot undo a write."""
    self._check_inplace_autograd()
    jt = _owner.jt
    shape, strides = tuple(self.shape), self.stride()
    if any(n > 1 and st == 0 for n, st in zip(shape, strides)):
        if not fill:
            _expanded_write_error()
        if mask is None:
            # A scalar fill needs only one representative of each broadcast axis.
            unique = tuple(1 if st == 0 else n for n, st in zip(shape, strides))
            self.as_strided(unique, strides).fill_(value)
            return self
    from jittor._core.var import device_scope_like
    with device_scope_like(self, prefer_reference=True):
        # Rebase to a non-overlapping span, keeping the version and autograd
        # edge to the original view. Offsets are relative to its first element.
        flat, offsets = _overlap_span(self)
        if mask is not None:
            offsets = offsets[mask.broadcast(shape).reshape(-1)]
        if accumulate:
            if isinstance(value, _NativeVar):
                value = value.broadcast(shape).cast(self.dtype)
            else:
                value = jt.full(shape, value, dtype=self.dtype).stop_grad()
            updated = flat.index_add(0, offsets, value.reshape(-1))
            if not flat.requires_grad and not value.requires_grad:
                updated = updated.stop_grad()
            flat.copy_(updated)
        else:
            if isinstance(value, _NativeVar) and value.ndim:
                value = value.reshape(-1)
            flat[offsets] = value
    return self


def _api_masked_fill(self, mask, value):
    from ..numerical.indexing import _masked_fill_value
    value = _masked_fill_value(self, mask, value)
    if not _maybe_overlapping_view(self):
        result = _owner.jt.masked_fill(_inplace_view_input(self), mask, value)
        return _ip(self, result)
    return _write_overlapping_view(self, value, mask=mask, fill=True)


def _torch_contains(self, key):
    try:
        return _native_contains(self, key)
    except _owner.jt.JittorShapeError:
        if not isinstance(key, _NativeVar):
            raise
        rank = max(key.ndim, self.ndim)
        for i, (a, b) in enumerate(zip(reversed(key.shape), reversed(self.shape)), 1):
            if a != b and a != 1 and b != 1:
                raise RuntimeError(
                    f"The size of tensor a ({a}) must match the size of tensor b ({b}) "
                    f"at non-singleton dimension {rank - i}") from None
        raise


def _index_error(exc):
    # Native USER_INDEX_CHECK appends the C++ source location.
    return IndexError(str(exc).split(" (getitem_op.cc:", 1)[0].split(" (setitem_op.cc:", 1)[0])


def _assignment_shape_error(self, slices, value):
    # Recover the selected shape only on a failed native assignment.
    shape = list(self[slices].shape)
    value = _strip_assignment_leading_axes(value, len(shape))
    src = list(value.shape)
    if len(src) > len(shape):
        return RuntimeError(
            f"expand({_var_type(value)}{{{src}}}, size={shape}): the number of sizes provided "
            f"({len(shape)}) must be greater or equal to the number of dimensions in the tensor ({len(src)})")
    for i, (a, b) in enumerate(zip(reversed(shape), reversed(src)), 1):
        if a != b and b != 1:
            return RuntimeError(
                f"The expanded size of the tensor ({a}) must match the existing size ({b}) at "
                f"non-singleton dimension {len(shape) - i}.  Target sizes: {shape}.  Tensor sizes: {src}")
    return RuntimeError(f"shape mismatch: value tensor of shape {src} cannot be broadcast "
                        f"to indexing result of shape {shape}")


def _torch_setitem(self, slices, value):
    try:
        _torch_setitem_impl(self, slices, value)
    except _owner.jt.JittorIndexError as exc:
        raise _index_error(exc) from None
    except _owner.jt.JittorError as exc:
        if isinstance(value, _NativeVar) and str(exc).startswith(
                ("Data dimension not match", "cannot assign a value of shape")):
            raise _assignment_shape_error(self, slices, value) from None
        raise


def _torch_setitem_impl(self, slices, value):
    if not isinstance(value, _ASSIGNMENT_TYPES):
        if isinstance(value, _owner.np.integer):
            value = int(value)
        else:
            from ..core import _storage_argument_name
            raise TypeError(f"can't assign a {_storage_argument_name(value)} to a {_var_type(self)}")
    if slices is False:
        return self
    if _try_captured_indexed_store(self, slices, value):
        return self
    if _try_scalar_slice_fill(self, slices, value):
        return self
    # Same-device, rank-matched basic slices need no mask conversion,
    # leading singleton removal or advanced index migration. Leave detached
    # storage writes and first-time gradient acquisition to the paths below.
    if (type(slices) is tuple and isinstance(value, _NativeVar)
            and getattr(self, "_torch_unsafe_view_owner", None) is None
            and not _owner.jt.flags.no_grad and self.requires_grad
            and self.placement_backend >= 0
            and self.placement_backend == value.placement_backend
            and _basic_assignment_rank(slices, self.ndim) == value.ndim
            and not _maybe_overlapping_view(self)):
        self._check_inplace_autograd()
        return _commit_grad_indexed_assignment(self, slices, value)
    slices = _normalize_index_sequence(slices)
    raw_parts = slices if isinstance(slices, tuple) else (slices,)
    raw_meta_mask_ids = ()
    if getattr(self, "_is_meta", False):
        raw_meta_mask_ids = frozenset(
            id(p)
            for p in raw_parts
            if isinstance(p, _NativeVar)
            and getattr(p, "_is_meta", False)
            and _jittor_dtype_name(p.dtype) in ("bool", "uint8")
        )
    slices = _normalize_getitem_index(self, slices)
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _orig_setitem = _native['_orig_setitem']
    slices = _drop_trailing_full_slices(self, slices)
    saved_meta_indices = ()
    if getattr(self, "_is_meta", False):
        # Snapshot non-scalar index operands AFTER forward index conversion
        # (so custom __index__ side effects have completed and consumed 0-D
        # scalars are excluded) and BEFORE _align_advanced_index moves them.
        post_parts = slices if isinstance(slices, tuple) else (slices,)
        saved_meta_indices = tuple(
            (
                p,
                int(p._version),
                id(p) in raw_meta_mask_ids,
                _jittor_dtype_name(p.dtype) in ("bool", "uint8"),
            )
            for p in post_parts
            if isinstance(p, _NativeVar) and p.ndim >= 1
        )
    slices = _align_advanced_index(self, slices)
    _validate_tuple_advanced_index_shapes(self, slices)
    _check_uint8_masked_fill_rejection(slices, value)
    self._check_inplace_autograd()
    if getattr(self, "_is_meta", False):
        parts = slices if isinstance(slices, tuple) else (slices,)
        if any(isinstance(p, _NativeVar) and _jittor_dtype_name(p.dtype) in ("bool", "uint8")
               for p in parts):
            val_is_var = isinstance(value, _NativeVar)
            val_rg = val_is_var and bool(value.requires_grad)
            if not _owner.jt.flags.no_grad and (self.requires_grad or val_rg):
                if self.requires_grad:
                    if self.is_leaf:
                        raise RuntimeError(
                            "a leaf Variable that requires grad is being used in an in-place operation."
                        )
                    if self._view_base_is_trainable_leaf():
                        raise RuntimeError(
                            "a view of a leaf Variable that requires grad is being used in an in-place operation."
                        )
                for idx_var, _, _, _ in saved_meta_indices:
                    if idx_var._is_inference():
                        raise RuntimeError(
                            "Inference tensors cannot be saved for backward. "
                            "Please do not use Tensors created in inference mode in computation tracked by autograd."
                        )
                if self.requires_grad and val_rg:
                    dst_term = _MetaMaskedDstEdge(saved_meta_indices)(self)
                    rhs_term = _MetaMaskedRhsEdge(self.shape, self.dtype, saved_meta_indices)(value)
                    proxy = dst_term + rhs_term
                elif val_rg:
                    proxy = _MetaMaskedRhsEdge(self.shape, self.dtype, saved_meta_indices)(value)
                else:
                    proxy = _MetaMaskedDstEdge(saved_meta_indices)(self)
                return _ip(self, proxy, preserve_storage=True)
            self._copy_into(self)
            return self
    overlap = _maybe_overlapping_view(self)
    if overlap:
        parts = slices if isinstance(slices, tuple) else (slices,)
        if _basic_assignment_rank(parts, self.ndim) >= 0:
            # Validate overlap on the selected region, not its enclosing view.
            target = self[slices]
            if not _owner.jt.flags.no_grad and self.requires_grad:
                target = self.as_strided(target.shape, target.stride(), target.storage_offset())
            if isinstance(value, _NativeVar):
                target.copy_(_strip_assignment_leading_axes(value, target.ndim))
            else:
                if not self.is_cuda and any(n > 1 and st == 0
                                            for n, st in zip(target.shape, target.stride())):
                    _expanded_write_error()
                target.fill_(value)
            return self
        if self.device.type == "cpu":
            return _assign_overlap_indices(self, slices, value)
    # A scalar mask adds a selection axis even for a scalar destination.
    if (isinstance(slices, _NativeVar)
            and slices.ndim == 0
            and _jittor_dtype_name(slices.dtype) in ("bool", "uint8")):
        tensor_value = isinstance(value, _NativeVar)
        track_grad = not _owner.jt.flags.no_grad and (
            self.requires_grad or (tensor_value and value.requires_grad))
        if tensor_value:
            # Leading ones broadcast to either selection length. Only an
            # explicit zero-length selection axis depends on the mask value.
            shape = tuple(value.shape)
            value = _strip_assignment_leading_axes(value, self.ndim)
            fits = all(size == 1 or size == dim
                       for size, dim in zip(reversed(value.shape), reversed(self.shape)))
            if not fits or value.ndim > self.ndim:
                selected = bool(slices.item())
                if not fits or selected or value.ndim != self.ndim + 1 or value.shape[0] != 0:
                    expected = (int(selected), *self.shape)
                    raise RuntimeError(
                        f"shape mismatch: value tensor of shape {shape} cannot be broadcast "
                        f"to indexing result of shape {expected}"
                    )
                if not track_grad:
                    return self
                # An empty RHS cannot broadcast to self. Its empty sum keeps
                # the source edge for backward without reading any elements.
                value = value.sum()
        if not track_grad and not bool(slices.item()):
            return self
        if tensor_value:
            if _var_is_cpu_resident(value) and not _var_is_cpu_resident(self):
                value = _make_cuda_resident(value)
            elif not _var_is_cpu_resident(value) and _var_is_cpu_resident(self):
                value = _make_cpu_resident(value)
            updated = value.cast(self.dtype)
            if tuple(updated.shape) != tuple(self.shape):
                updated = updated.broadcast(self.shape)
        else:
            updated = _owner.jt.full_like(self, value).stop_grad()
        if track_grad:
            # A scalar mask selects the whole destination or none of it.
            # Keep both gradient edges on device without dispatching a
            # zero-dimensional mask to backend setitem kernels.
            mask = slices != 0 if _jittor_dtype_name(slices.dtype) == "uint8" else slices
            updated = _owner.jt.ternary(mask, updated, _inplace_view_input(self))
        return _ip(self, updated, preserve_storage=True, defer_self_rebase=track_grad)
    # Jittor's indexed-assignment backward exposes one gradient row per
    # selected position when a rank-1 parameter is assigned through a lower
    # rank boolean mask (for example Wav2Vec2 SpecAugment's
    # ``hidden_states[mask] = masked_spec_embed``). Torch reduces that RHS
    # gradient to the parameter's shape. Express the same update as a
    # device-resident blend so the normal broadcast backward performs the
    # reduction without changing the visible in-place holder.
    if (isinstance(slices, _NativeVar)
            and _jittor_dtype_name(slices.dtype) in ("bool", "uint8")
            and isinstance(value, _NativeVar)
            and len(slices.shape) + 1 == len(self.shape)
            and tuple(value.shape) == (int(self.shape[-1]),)):
        mask = slices.unsqueeze(-1).broadcast(self.shape)
        rhs_shape = (1,) * len(slices.shape) + (int(self.shape[-1]),)
        expanded = value.reshape(rhs_shape).broadcast(self.shape)
        _ip(self, _owner.jt.ternary(mask, expanded, _inplace_view_input(self)), preserve_storage=True)
        return self
    # A prefix/full boolean mask assigned a scalar (for example vLLM GDN's
    # ``initial_state[~prefill_has_initial_state, ...] = 0``) is a pure
    # elementwise blend. Expressing it with ``jt.ternary`` avoids native
    # setitem's synchronous ``jt.where(mask)`` GPU->CPU nonzero round-trip.
    if (isinstance(slices, _NativeVar)
            and getattr(self, "_torch_data_owner", None) is None
            and _jittor_dtype_name(slices.dtype) in ("bool", "uint8")
            and 1 <= slices.ndim <= self.ndim
            and tuple(int(d) for d in slices.shape) == tuple(int(d) for d in self.shape[:slices.ndim])
            and _var_is_cpu_resident(slices) == _var_is_cpu_resident(self)
            and (isinstance(value, (int, float, bool))
                 or (isinstance(value, _NativeVar) and value.ndim == 0))):
        from jittor._core.var import device_scope_like
        with device_scope_like(self, prefer_reference=True):
            mask = slices != 0 if _jittor_dtype_name(slices.dtype) == "uint8" else slices
            if mask.ndim < self.ndim:
                mask = mask.reshape(tuple(mask.shape) + (1,) * (self.ndim - mask.ndim))
            if overlap:
                return _write_overlapping_view(self, value, mask=mask, fill=True)
            mask = mask.broadcast(self.shape)
            if isinstance(value, _NativeVar):
                rhs = value
                if _var_is_cpu_resident(rhs) and not _var_is_cpu_resident(self):
                    rhs = _make_cuda_resident(rhs, device=self.device)
                elif not _var_is_cpu_resident(rhs) and _var_is_cpu_resident(self):
                    rhs = _make_cpu_resident(rhs)
                elif not _var_is_cpu_resident(rhs) and not _var_is_cpu_resident(self):
                    if getattr(rhs, "device", None) != getattr(self, "device", None):
                        rhs = _owner._move_to_cuda_index(rhs, self.device)
                rhs = rhs.cast(self.dtype).broadcast(self.shape)
            else:
                rhs = _owner.jt.full(self.shape, value, dtype=self.dtype)
            _ip(self, _owner.jt.ternary(mask, rhs, _inplace_view_input(self)), preserve_storage=True)
        return self
    # A lower-rank boolean mask with a per-selected-row source (for example
    # SmolVLM's ``image_embeds[image_mask] = image_hidden_states[...]``) must
    # preserve the source graph. Native setitem mutates the destination
    # without an autograd edge, so the vision tower and connector receive no
    # gradients. Torch's masked-scatter expresses the same update as ``where``
    # and is differentiable with respect to ``value``.
    if (not _owner.jt.flags.no_grad
            and isinstance(slices, _NativeVar)
            and _jittor_dtype_name(slices.dtype) in ("bool", "uint8")
            and isinstance(value, _NativeVar)
            and len(slices.shape) < len(self.shape)
            and len(value.shape) == len(self.shape) - len(slices.shape) + 1):
        try:
            trailing = 1
            for dimension in self.shape[len(slices.shape):]:
                trailing *= int(dimension)
            selected = int(slices.sum().item())
            if selected > 0 and int(value.numel()) == selected * trailing:
                expanded_mask = slices.reshape(
                    tuple(slices.shape) + (1,) * (len(self.shape) - len(slices.shape))
                ).broadcast(self.shape)
                _ip(self, _owner.masked_scatter(_inplace_view_input(self), expanded_mask, value), preserve_storage=True)
                return self
        except _owner.EXPECTED as exc:
            _owner.swallowed(
                "torch/installers/tensor.py _torch_setitem: differentiable masked assignment",
                exc,
            )
    if _set_data_owner(self, slices, value):
        return self
    if isinstance(value, _NativeVar):
        # torch copies a value into the destination's placement, so
        # `cuda_t[...] = cpu_value` and `cpu_t[...] = cuda_value` both work.
        # Jittor dispatches the assignment on placement and rejects the mix
        # ("Expected all tensor inputs on the same backend and device"), which
        # is what a layout block hits when it writes a host grid into a device
        # position tensor. Move the value onto the destination's placement
        # first; the same-placement path is untouched.
        if _var_is_cpu_resident(value) and not _var_is_cpu_resident(self):
            value = _make_cuda_resident(value)
        elif not _var_is_cpu_resident(value) and _var_is_cpu_resident(self):
            value = _make_cpu_resident(value)
        if value.ndim and value.shape[0] == 1:
            parts = slices if isinstance(slices, tuple) else (slices,)
            def _is_scalar_int_var(item):
                return (isinstance(item, _NativeVar) and item.ndim == 0
                        and _jittor_dtype_name(item.dtype).startswith(("int", "uint")))
            if all(not isinstance(part, tuple) and (_is_basic_index(part) or _is_scalar_int_var(part))
                   for part in parts):
                # Integer indices remove axes and None inserts axes. Slices
                # and Ellipsis preserve the rank of the axes they select.
                removed = sum(
                    isinstance(part, _owner.numbers.Integral) or _is_scalar_int_var(part)
                    for part in parts
                )
                inserted = sum(part is None for part in parts)
                region_rank = self.ndim - removed + inserted
                if region_rank >= 0:
                    value = _strip_assignment_leading_axes(value, region_rank)
    try:
        mask = slices
        if isinstance(mask, _NativeVar) and _jittor_dtype_name(mask.dtype) in ("bool", "uint8") \
                and isinstance(value, _NativeVar) \
                and 0 < len(mask.shape) <= len(self.shape):
            # Region selected by a bool mask has shape
            # (N, *self.shape[mask.ndim:]). Drop only provably redundant
            # leading singleton axes from value until ranks agree.
            region_rank = 1 + (len(self.shape) - len(mask.shape))
            value = _strip_assignment_leading_axes(value, region_rank)
    except _owner.EXPECTED as exc:
        _owner.swallowed("torch/installers/tensor.py _torch_setitem: mask = slices", exc)
    if (not _owner.jt.flags.no_grad and isinstance(value, _NativeVar)
            and value.requires_grad and not self.requires_grad):
        return _ip(self, self.setitem(slices, value), preserve_storage=True)
    if _owner.jt.flags.no_grad or not self.requires_grad:
        # Detached indexed stores must keep shared allocations (NumPy,
        # DLPack and retained aliases), like copy_ and the other in-place ops.
        fused, pair_tag = interleaved_rope.try_pair_assignment(self, slices, value)
        private_result = False
        if fused is not None:
            rhs = fused
        else:
            functional = self.setitem
            if (_owner.jt.compiler.has_rocm and _owner.jt.flags.no_grad
                    and type(self) is _context.target_namespace.Tensor and not self._mem_ptr_now):
                descriptor = _native['_native_functional_setitem']
                if descriptor is not None:
                    expected = descriptor.__get__(self, type(self))
                    private_result = type(functional) is type(expected) and functional == expected
            rhs = functional(slices, value)
        result = _ip(self, rhs, preserve_storage=True, fresh_result=True,
                     fresh_basic_result=private_result)
        interleaved_rope.remember_pair_assignment(self, pair_tag)
        return result
    if getattr(self, "_torch_unsafe_view_owner", None) is not None:
        return _ip(self, self.setitem(slices, value), preserve_storage=True)
    return _commit_grad_indexed_assignment(self, slices, value, orig_setitem=_orig_setitem)


#: Depth of `_optimizer_write_scope`: readers resolved for a whole group.
_OPTIMIZER_WRITES = [0]


@contextlib.contextmanager
def _optimizer_write_scope():
    """Resolve every reader once for a group of optimizer stores.

    Each in-place store otherwise resolves the destination storage's readers
    with a full `sync_all` -- three stores per parameter for AdamW, which on
    an Ascend 910B3 was 1.19 s of a 4.7 s ten-step `qwen3_train`. In an
    optimizer update a parameter's readers are upstream of its new value, so
    one sweep before the group covers them; the stores then only materialize
    their own source.
    """
    if _step_capture.active():
        # Captured optimizer stores stay symbolic until StepCapture commits
        # the whole step; flushing here would run the kept graph mid-step and
        # double-apply earlier parameter groups on multi-group optimizers.
        yield
        return
    _owner.jt.sync_all()
    _OPTIMIZER_WRITES[0] += 1
    try:
        yield
    finally:
        _OPTIMIZER_WRITES[0] -= 1


def _copy_detached_storage(self, value, *, fresh_result=False, fresh_basic_result=False):
    # Optimizer buckets retain detached aliases of dense slices. Rebinding a
    # holder would leave those aliases reading the old allocation. Only use
    # the native imperative store when no differentiable RHS edge is needed.
    if not isinstance(value, _NativeVar):
        return False
    if not (_owner.jt.flags.no_grad
            or (not self.requires_grad and not value.requires_grad)):
        return False
    if (tuple(self.shape) != tuple(value.shape)
            or self.dtype != value.dtype):
        return False
    if _step_capture.active():
        # The capture logs graph writes and commits them to the original
        # storage at its boundary. Executing a store here would run part of
        # the step before that transaction can accept or refuse the graph.
        return False
    # Inference GraphReplay retains operators, not imperative storage writes.
    # A replay could reset a freshly built mask without repeating its indexed
    # updates. Refuse during warm-up, before a second call can mutate state.
    # Fresh unaliased intermediates created inside the warm-up (e.g. `xs += block(x)`)
    # are not external state; when handled by `_try_ordered_unaliased_inplace` they
    # stay pure graph nodes and become functional ops during capture.
    in_barrier = bool(getattr(_GRAPH_REPLAY_STATE, "stack", ()))
    entry_id = _CAPTURE_BARRIER_ENTRY_ID() if in_barrier else None
    capture_local = (not in_barrier) or (entry_id is not None and self.id > entry_id)
    # Only replay needs an early attempt, so a graph-local write can avoid
    # the barrier. Otherwise probe once below, after storage is ready.
    if in_barrier and self._mem_ptr_now:
        if (self.numel() and not _OPTIMIZER_WRITES[0] and not _step_capture.tracing()
                and capture_local
                and _owner.jt.core._try_ordered_unaliased_inplace(self, value)):
            return True
        _owner.jt.graph_replay_barrier("an in-place storage update requires step capture")
    if self.numel():
        # Establish the destination before a storage-preserving write. A
        # pending view may already alias a materialized base; graph rebinding
        # would lose that storage, its overlap guards and its gradient history.
        if not self._mem_ptr_now:
            if (not _OPTIMIZER_WRITES[0]
                    and capture_local
                    and _owner.jt.core._try_defer_unaliased_inplace(
                        self, value, fresh_result, fresh_basic_result)):
                return True
            self.sync(False, False)
            if self._mem_ptr_now and not capture_local:
                _owner.jt.graph_replay_barrier("an in-place storage update requires step capture")
        if not self._mem_ptr_now:
            # A deferred capture may still have no backing storage. Retain its
            # graph write instead of calling the imperative primitive on null.
            return False
        if (not _OPTIMIZER_WRITES[0] and not _step_capture.tracing()
                and _owner.jt.core._try_ordered_unaliased_inplace(self, value)):
            return True
        # Native storage writes preserve their own pending readers, including
        # those of materialized logical views. Publish only this RHS rather
        # than sweeping unrelated sinks and breaking asynchronous overlap.
        value.sync(False, False)
        if not self._mem_ptr_now or not value._mem_ptr_now:
            # Still unbuilt after the sync: a call being captured for replay,
            # where the sync runs nothing. Such a tensor has no storage an
            # alias could be reading, so rebinding it loses nothing -- and
            # writing into it is impossible (`_copy_into needs an allocated
            # tensor`), which is what every `embeddings += ...` of a captured
            # BERT call raised.
            return False
        if (_CUDA_FAST_COPY is not None
                and not getattr(_GRAPH_REPLAY_STATE, "stack", ())
                and _CUDA_FAST_COPY(self, value)):
            return True
        if _owner.jt.flags.no_grad:
            if self._copy_view_into(value):
                return True
        else:
            with _owner.jt.no_grad():
                if self._copy_view_into(value):
                    return True
        self._copy_into(value, False)
    else:
        # A zero-byte store still advances the native shared write version.
        if _owner.jt.flags.no_grad:
            self._copy_into(value)
        else:
            with _owner.jt.no_grad():
                self._copy_into(value)
    return True


_SCALAR_INT_INDEX_DTYPES = ("int8", "int16", "int32", "int64", "uint16", "uint32", "uint64")
_SLICE_BOUND_VAR_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "uint16", "uint32", "uint64")
_INT_POW_RECEIVER_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64")


def _is_custom_index_atom(obj):
    """Type-level check (no instance attribute lookup) for custom ``__index__`` objects."""
    if (obj is None or obj is Ellipsis or type(obj) is int
            or isinstance(obj, (bool, _owner.np.bool_, _NativeVar, _owner.np.ndarray, list, tuple))):
        return False
    return getattr(type(obj), "__index__", None) is not None


def _has_custom_index(index):
    """Pure type check (no ``__index__`` or ``.item()`` calls) for custom index objects in ``index``."""
    if isinstance(index, slice):
        return (_is_custom_index_atom(index.step)
                or _is_custom_index_atom(index.start)
                or _is_custom_index_atom(index.stop))
    if isinstance(index, tuple):
        for part in index:
            if isinstance(part, slice):
                if (_is_custom_index_atom(part.step)
                        or _is_custom_index_atom(part.start)
                        or _is_custom_index_atom(part.stop)):
                    return True
            elif _is_custom_index_atom(part):
                return True
        return False
    return _is_custom_index_atom(index)


def _normalize_slice_bound_once(bound):
    """Normalize a single slice bound once using Python integer-index semantics."""
    if bound is None:
        return None
    if type(bound) is int:
        return bound
    if isinstance(bound, _owner.np.bool_):
        return int(bound)
    if (isinstance(bound, _NativeVar) and bound.ndim == 0
            and _jittor_dtype_name(bound.dtype) in _SLICE_BOUND_VAR_DTYPES):
        if getattr(bound, "_is_meta", False):
            raise RuntimeError("Tensor.item() cannot be called on meta tensors")
        return int(bound.item())
    return operator.index(bound)


def _normalize_scalar_index_once(part):
    """Normalize a non-bool integer-like index element once via type-level ``operator.index``."""
    if (part is None or part is Ellipsis or type(part) is int
            or isinstance(part, (bool, _owner.np.bool_, slice, _NativeVar, _owner.np.ndarray, list, tuple))):
        return part
    if getattr(type(part), "__index__", None) is not None:
        return operator.index(part)
    return part


def _normalize_slice_bounds_once(slices):
    """Evaluate custom ``__index__`` / 0-D tensor bounds once in left-to-right tuple and ``step -> start -> stop`` order."""
    if isinstance(slices, slice):
        step = _normalize_slice_bound_once(slices.step)
        if step == 0:
            raise ValueError("slice step cannot be zero")
        start = _normalize_slice_bound_once(slices.start)
        stop = _normalize_slice_bound_once(slices.stop)
        if start is slices.start and stop is slices.stop and step is slices.step:
            return slices
        return slice(start, stop, step)
    if isinstance(slices, tuple):
        out = None
        for idx, part in enumerate(slices):
            if isinstance(part, slice):
                norm = _normalize_slice_bounds_once(part)
            else:
                norm = _normalize_scalar_index_once(part)
            if norm is not part:
                if out is None:
                    out = list(slices)
                out[idx] = norm
        return tuple(out) if out is not None else slices
    return _normalize_scalar_index_once(slices)


def _is_noop_full_slice(part, dim_size):
    step = part.step
    if step is not None and step != 1:
        return False
    start = part.start
    if start is not None and start != 0:
        return False
    stop = part.stop
    if stop is not None and stop < dim_size:
        return False
    return True


def _is_bool_scalar_leaf(node):
    return (isinstance(node, (bool, _owner.np.bool_))
            or (isinstance(node, _NativeVar) and node.ndim == 0
                and _jittor_dtype_name(node.dtype) == "bool"))


def _check_uint8_masked_fill_rejection(slices, value):
    """Match PyTorch's ``masked_fill_`` Byte-mask rejection for single non-scalar uint8 mask + 1-element RHS."""
    is_single_elem = (
        isinstance(value, (int, float, complex, bool, _owner.np.generic))
        or (isinstance(value, _NativeVar) and value.numel() == 1)
    )
    if not is_single_elem:
        return
    parts = slices if isinstance(slices, tuple) else (slices,)
    u8_masks = 0
    for part in parts:
        if isinstance(part, _NativeVar):
            dt = _jittor_dtype_name(part.dtype)
            if part.ndim == 0:
                if dt in ("bool", "uint8"):
                    return
                continue
            if dt == "uint8":
                u8_masks += 1
            else:
                return
        elif isinstance(part, (bool, _owner.np.bool_)):
            return
        elif (part is None or part is Ellipsis or isinstance(part, slice)
              or isinstance(part, _owner.numbers.Integral)):
            continue
        else:
            return
    if u8_masks == 1:
        raise RuntimeError(
            "masked_fill_ only supports boolean masks, but got mask with dtype Byte"
        )


def _validate_tuple_advanced_index_shapes(self, slices):
    """Validate mask shapes and multi-advanced-index broadcast compatibility eagerly.

    Runs before in-place mutation commits (and tuple reads) so incompatible
    mixed mask / integer tensor shapes raise ``IndexError`` immediately without
    mutating storage, replacing the destination graph, or incrementing ``_version``.
    """
    self_is_meta = bool(getattr(self, "_is_meta", False))
    if isinstance(slices, _NativeVar):
        dt = _jittor_dtype_name(slices.dtype)
        if dt in ("bool", "uint8") and slices.ndim >= 1:
            if slices.ndim > self.ndim:
                raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
            if (not self_is_meta
                    and tuple(int(d) for d in slices.shape) != tuple(int(d) for d in self.shape[:slices.ndim])):
                raise IndexError(
                    f"The shape of the mask {list(slices.shape)} at index 0 does not match "
                    f"the shape of the indexed tensor {list(self.shape)} at index 0"
                )
        return
    if not isinstance(slices, tuple):
        return
    adv_items = []
    has_mask = False
    for part in slices:
        if isinstance(part, _NativeVar):
            dt = _jittor_dtype_name(part.dtype)
            if dt in ("bool", "uint8"):
                has_mask = True
                adv_items.append(part)
            elif part.ndim >= 1:
                adv_items.append(part)
        elif isinstance(part, list):
            adv_items.append(part)
    if not has_mask and len(adv_items) < 2:
        return

    widths = []
    ellipsis_count = 0
    for part in slices:
        if part is None:
            widths.append(0)
        elif part is Ellipsis:
            ellipsis_count += 1
            widths.append(0)
        elif isinstance(part, _NativeVar) and _jittor_dtype_name(part.dtype) in ("bool", "uint8"):
            widths.append(int(part.ndim))
        else:
            widths.append(1)
    if ellipsis_count > 1:
        return
    remaining = self.ndim - sum(widths)
    if remaining < 0:
        raise IndexError(f"too many indices for tensor of dimension {self.ndim}")

    def _rect_seq_shape(node):
        if isinstance(node, (list, tuple)):
            if not node:
                return (0,)
            first = _rect_seq_shape(node[0])
            if first is None:
                return None
            for elem in node[1:]:
                if _rect_seq_shape(elem) != first:
                    return None
            return (len(node),) + first
        if isinstance(node, _NativeVar):
            return tuple(int(d) for d in node.shape)
        if isinstance(node, _owner.np.ndarray):
            return tuple(int(d) for d in node.shape)
        return ()

    if self_is_meta:
        # PyTorch meta index_put_ validates rank (above) but skips mask-shape
        # and data-dependent broadcast checks on meta destinations.
        return
    capturing = _owner.jt.core._state_capture_active() or _owner.jt.core.graph_capture_active()
    adv_shapes = []
    axis = 0
    for part, width in zip(slices, widths):
        if part is Ellipsis:
            axis += remaining
            continue
        if part is None:
            continue
        if isinstance(part, _NativeVar):
            dt = _jittor_dtype_name(part.dtype)
            if dt in ("bool", "uint8"):
                if width > 0:
                    if tuple(int(d) for d in part.shape) != tuple(int(d) for d in self.shape[axis:axis + width]):
                        raise IndexError(
                            f"The shape of the mask {list(part.shape)} at index 0 does not match "
                            f"the shape of the indexed tensor {list(self.shape)} at index {axis}"
                        )
                if len(adv_items) >= 2 and not capturing and not self_is_meta and not getattr(part, "_is_meta", False):
                    if width == 0:
                        selected = 1 if bool(part.item()) else 0
                    elif dt == "uint8":
                        selected = int((part != 0).sum().item())
                    else:
                        selected = int(part.sum().item())
                    adv_shapes.append((selected,))
                axis += width
                continue
            if part.ndim >= 1:
                adv_shapes.append(tuple(int(d) for d in part.shape))
            axis += width
            continue
        if isinstance(part, list):
            seq_shape = _rect_seq_shape(part)
            if seq_shape is not None:
                adv_shapes.append(seq_shape)
        axis += width

    if len(adv_shapes) < 2:
        return
    max_rank = max(len(s) for s in adv_shapes)
    for k in range(1, max_rank + 1):
        dim_size = 1
        for s in adv_shapes:
            if k <= len(s):
                d = s[-k]
                if d != 1:
                    if dim_size == 1:
                        dim_size = d
                    elif dim_size != d:
                        shapes_str = ", ".join(str(list(sh)) for sh in adv_shapes)
                        raise IndexError(
                            f"shape mismatch: indexing tensors could not be broadcast together "
                            f"with shapes {shapes_str}"
                        )


def _bool_seq_ndim(obj):
    """Return ndim >= 1 if ``obj`` is a non-empty rectangular nested list/tuple of booleans (including 0-D bool Vars), else 0."""
    if not isinstance(obj, (list, tuple)) or not obj:
        return 0
    cur = obj
    while isinstance(cur, (list, tuple)):
        if not cur:
            return 0
        cur = cur[0]
    if not _is_bool_scalar_leaf(cur):
        return 0

    def _shape(node):
        if isinstance(node, (list, tuple)):
            if not node:
                return None
            first = _shape(node[0])
            if first is None:
                return None
            for elem in node[1:]:
                if _shape(elem) != first:
                    return None
            return (len(node),) + first
        if _is_bool_scalar_leaf(node):
            return ()
        return None

    shape = _shape(obj)
    return len(shape) if shape is not None else 0


def _materialize_sequence_index(data, seq):
    """Convert a Python ``list``/``tuple`` index into a fresh Tensor at its tuple position.

    Matches PyTorch's ``sequenceToVariable()``:
    - Rectangular nested boolean lists/tuples become ``torch.bool`` tensors.
    - Numeric sequences (including floats such as ``[1.]`` / ``[1.5]``) become
      ``torch.int64`` tensors so subsequent custom ``__index__`` mutations of
      the Python list cannot alter already-consumed indices.
    - Invalid leaf types such as ``str``/``bytes`` raise ``TypeError`` immediately.
    """
    torch = get_install_context(_owner.jt).target_namespace
    if _bool_seq_ndim(seq) > 0:
        def _to_bool_list(node):
            if isinstance(node, (list, tuple)):
                return [_to_bool_list(elem) for elem in node]
            if isinstance(node, _NativeVar):
                return bool(node.item())
            return bool(node)
        return torch.tensor(_to_bool_list(seq), dtype=torch.bool, device=data.device)
    as_list = list(seq) if isinstance(seq, tuple) else seq
    if len(as_list) == 0:
        return torch.tensor([], dtype=torch.int64, device=data.device)

    def _convert_node(node):
        if isinstance(node, (list, tuple)):
            return [_convert_node(elem) for elem in node]
        if isinstance(node, (str, bytes)):
            raise TypeError(f"new(): invalid data type '{type(node).__name__}'")
        if isinstance(node, (complex, _owner.np.complexfloating)):
            raise TypeError(f"can't convert complex to int")
        if isinstance(node, _NativeVar):
            if node.ndim == 0:
                return int(node.item())
            return node
        if isinstance(node, _owner.np.ndarray):
            if node.dtype.kind not in ("b", "i", "u", "f"):
                raise TypeError(f"new(): invalid data type '{node.dtype}'")
            if node.ndim == 0:
                return int(node.item())
            return node.astype(_owner.np.int64).tolist()
        if isinstance(node, (bool, _owner.np.bool_, int, float, _owner.np.integer, _owner.np.floating)):
            return int(node)
        if getattr(type(node), "__index__", None) is not None:
            return operator.index(node)
        raise TypeError(f"new(): invalid data type '{type(node).__name__}'")

    converted = _convert_node(as_list)
    arr = _owner.np.asarray(converted, dtype=_owner.np.int64)
    return torch.tensor(arr, dtype=torch.int64, device=data.device)


def _prepare_tuple_index_ltr(data, index):
    """Unified left-to-right tuple validation and normalization matching PyTorch's ``applySlicing``.

    Activated only when ``index`` contains a non-Tensor multi-dim boolean mask
    (NumPy ndarray / nested bool list) or a custom ``__index__`` element/bound,
    avoiding extra tensor synchronization on ordinary tuples:

    - Validates ``count_specified_dimensions <= data.ndim`` before running any
      user-defined ``__index__`` conversion.
    - Expands ``Ellipsis`` using PyTorch's ``count_specified_dimensions`` rules
      (Tensor bool masks count as ``mask.ndim``; ndarray/list masks count as 1).
    - Walks the tuple strictly left-to-right:
      - Normalizes slices in ``step -> start -> stop`` order (including 0-D
        tensor bounds so later ``__index__`` side effects cannot mutate earlier
        bounds), validates ``step > 0``, and validates overflowing slices.
      - Snapshots 0-D bool/uint8 tensor masks, 0-D integer tensor indices, and
        Python ``list``/``tuple`` sequences at their tuple position when a
        custom ``__index__`` is present, while preserving Tensor/ndarray alias
        semantics and deferring advanced Tensor dtype checks until after basic
        slicing completes.
      - Rejects ``str``/``bytes`` with ``TypeError`` and invalid basic scalars
        with ``IndexError`` at their tuple position.
    """
    if not isinstance(index, tuple):
        return index
    has_custom = _has_custom_index(index)
    dst_is_meta = bool(getattr(data, "_is_meta", False))
    has_np_0d_mask = False
    has_meta_0d = False
    non_tensor_mask_ndims = None
    for idx, item in enumerate(index):
        m_ndim = 0
        if isinstance(item, _NativeVar):
            if (item.ndim == 0 and getattr(item, "_is_meta", False)
                    and _jittor_dtype_name(item.dtype) in _VALID_INDEX_VAR_DTYPES):
                has_meta_0d = True
        elif isinstance(item, slice):
            if any(
                isinstance(b, _NativeVar) and b.ndim == 0 and getattr(b, "_is_meta", False)
                and _jittor_dtype_name(b.dtype) in _SLICE_BOUND_VAR_DTYPES
                for b in (item.step, item.start, item.stop)
            ):
                has_meta_0d = True
        elif isinstance(item, _owner.np.ndarray):
            if item.ndim == 0 and dst_is_meta:
                has_meta_0d = True
            elif item.ndim == 0 and (item.dtype.kind == "b" or item.dtype == _owner.np.uint8):
                has_np_0d_mask = True
            elif (item.dtype.kind == "b" or item.dtype == _owner.np.uint8) and item.ndim >= 2:
                m_ndim = int(item.ndim)
        elif isinstance(item, (list, tuple)):
            bl_ndim = _bool_seq_ndim(item)
            if bl_ndim >= 2:
                m_ndim = bl_ndim
        if m_ndim >= 2:
            if non_tensor_mask_ndims is None:
                non_tensor_mask_ndims = {}
            non_tensor_mask_ndims[idx] = m_ndim
    if not non_tensor_mask_ndims and not has_np_0d_mask and not has_custom and not has_meta_0d:
        return index

    shape = data.shape
    ndim = len(shape)
    specified = 0
    ellipsis_count = 0
    for item in index:
        if item is Ellipsis:
            ellipsis_count += 1
        elif item is None or isinstance(item, (bool, _owner.np.bool_)):
            continue
        elif isinstance(item, _NativeVar) and _jittor_dtype_name(item.dtype) in ("bool", "uint8"):
            specified += int(item.ndim)
        else:
            specified += 1
    if specified > ndim:
        if has_custom or has_np_0d_mask or has_meta_0d:
            raise IndexError(f"too many indices for tensor of dimension {ndim}")
        return index
    if ellipsis_count > 1 and not has_meta_0d:
        return index

    expanded = []
    expanded_mask_ndims = []
    ellipsis_fill = max(0, ndim - specified)
    for idx, item in enumerate(index):
        if item is Ellipsis:
            if non_tensor_mask_ndims or has_np_0d_mask:
                for _ in range(ellipsis_fill):
                    expanded.append(slice(None))
                    expanded_mask_ndims.append(0)
            else:
                expanded.append(Ellipsis)
                expanded_mask_ndims.append(0)
        else:
            expanded.append(item)
            expanded_mask_ndims.append(non_tensor_mask_ndims.get(idx, 0) if non_tensor_mask_ndims else 0)

    result = []
    dim = 0
    ellipsis_expanded = False
    for item, non_tensor_ndim in zip(expanded, expanded_mask_ndims):
        if item is Ellipsis:
            result.append(Ellipsis)
            if not ellipsis_expanded:
                dim += ellipsis_fill
                ellipsis_expanded = True
            continue
        if isinstance(item, slice):
            norm = _normalize_slice_bounds_once(item)
            if norm.step is not None and norm.step <= 0:
                raise ValueError("step must be greater than zero")
            if dim < ndim:
                result.append(norm)
                dim += 1
                continue
            if _is_noop_full_slice(norm, 0):
                continue
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})"
            )
        if item is None or isinstance(item, (bool, _owner.np.bool_)):
            result.append(item)
            continue
        if isinstance(item, (str, bytes)):
            raise TypeError(f"new(): invalid data type '{type(item).__name__}'")
        if isinstance(item, _NativeVar):
            dt = _jittor_dtype_name(item.dtype)
            if dt in ("bool", "uint8"):
                if item.ndim == 0 and getattr(item, "_is_meta", False):
                    raise RuntimeError("Tensor.item() cannot be called on meta tensors")
                if has_custom and item.ndim == 0:
                    result.append(bool(item.item()))
                else:
                    result.append(item)
                    dim += int(item.ndim)
                continue
            if (has_custom or has_meta_0d) and item.ndim == 0 and dt in _SCALAR_INT_INDEX_DTYPES:
                if getattr(item, "_is_meta", False):
                    raise RuntimeError("Tensor.item() cannot be called on meta tensors")
                val = int(item.item())
                if val > (1 << 63) - 1:
                    raise RuntimeError("value cannot be converted to type int64_t without overflow")
                if dim >= ndim:
                    raise IndexError(f"too many indices for tensor of dimension {ndim}")
                dim_size = int(shape[dim])
                if val < -dim_size or val >= dim_size:
                    raise IndexError(f"index {val} is out of bounds for dimension {dim} with size {dim_size}")
                result.append(val)
                dim += 1
                continue
            # Leave non-0D / non-integer Tensor validation until after basic slicing,
            # matching PyTorch (and preserving 1D/ND Tensor alias semantics).
            result.append(item)
            dim += 1
            continue
        if isinstance(item, _owner.np.ndarray):
            if dst_is_meta and item.ndim == 0:
                if item.dtype.kind not in ("b", "i", "u", "f", "c"):
                    raise TypeError(
                        f"can't convert np.ndarray of type {item.dtype.type}. "
                        "The only supported types are: float64, float32, float16, "
                        "complex64, complex128, int64, int32, int16, int8, uint8, and bool."
                    )
                raise RuntimeError("Tensor.item() cannot be called on meta tensors")
            if item.ndim == 0 and (item.dtype.kind == "b" or item.dtype == _owner.np.uint8):
                result.append(bool(item.item()) if has_custom else item)
                continue
            if has_custom or has_meta_0d:
                if item.ndim == 0:
                    if item.dtype.kind in ("i", "u", "f"):
                        val = int(item.item())
                        if dim >= ndim:
                            raise IndexError(f"too many indices for tensor of dimension {ndim}")
                        dim_size = int(shape[dim])
                        if val < -dim_size or val >= dim_size:
                            raise IndexError(f"index {val} is out of bounds for dimension {dim} with size {dim_size}")
                        result.append(val)
                        dim += 1
                        continue
                elif item.dtype not in (_owner.np.int64, _owner.np.bool_, _owner.np.uint8):
                    if item.dtype.kind in ("i", "u", "f"):
                        torch = get_install_context(_owner.jt).target_namespace
                        result.append(torch.tensor(item.astype(_owner.np.int64), dtype=torch.int64, device=data.device))
                        dim += 1
                        continue
            result.append(item)
            dim += non_tensor_ndim if non_tensor_ndim else 1
            continue
        if isinstance(item, (list, tuple)):
            if has_custom:
                mat = _materialize_sequence_index(data, item)
                result.append(mat)
                if _jittor_dtype_name(mat.dtype) == "bool":
                    dim += int(mat.ndim)
                else:
                    dim += 1
            else:
                result.append(item)
                dim += non_tensor_ndim if non_tensor_ndim else 1
            continue
        if type(item) is int or getattr(type(item), "__index__", None) is not None:
            norm_scalar = _normalize_scalar_index_once(item)
            if has_custom or has_meta_0d:
                if dim >= ndim:
                    raise IndexError(f"too many indices for tensor of dimension {ndim}")
                dim_size = int(shape[dim])
                if norm_scalar < -dim_size or norm_scalar >= dim_size:
                    raise IndexError(f"index {norm_scalar} is out of bounds for dimension {dim} with size {dim_size}")
            result.append(norm_scalar)
            dim += 1
            continue
        raise IndexError(
            f"only integers, slices (`:`), ellipsis (`...`), None and long or byte "
            f"Variables are valid indices (got {type(item).__name__})"
        )
    return tuple(result)


def _advanced_index_consumed_dims(part):
    if isinstance(part, _NativeVar):
        if _jittor_dtype_name(part.dtype) in ("bool", "uint8"):
            return int(part.ndim)
        return 1
    if isinstance(part, _owner.np.ndarray):
        if part.dtype.kind == "b" or part.dtype == _owner.np.uint8:
            return int(part.ndim)
        return 1
    if isinstance(part, (list, tuple)):
        bl_ndim = _bool_seq_ndim(part)
        if bl_ndim > 0:
            return bl_ndim
    return 1


def _classify_indexed_assignment(self, slices):
    """Classify already-normalized indexed assignment timing to match PyTorch.

    - ``"subview"``: any component creates a distinct intermediate view
      (``None``, scalar int/0D-int selection, scalar bool/0D-bool unsqueeze, or
      any slice that is not a no-op full-range unit-stride slice).
    - ``"full_range"``: empty tuple or only no-op full slices / ``Ellipsis``.
    - ``"advanced"``: advanced / boolean-mask indices combined exclusively with
      no-op full slices / ``Ellipsis``.
    """
    parts = slices if isinstance(slices, tuple) else (slices,)
    if not parts:
        return "full_range"
    shape = self.shape
    ndim = len(shape)
    ellipsis_count = 0
    consumed_total = 0
    has_advanced = False
    consumed_per_part = []
    for part in parts:
        if part is Ellipsis:
            ellipsis_count += 1
            consumed_per_part.append(0)
        elif part is None:
            return "subview"
        elif isinstance(part, (bool, _owner.np.bool_)):
            return "subview"
        elif isinstance(part, _owner.numbers.Integral):
            return "subview"
        elif isinstance(part, slice):
            consumed_total += 1
            consumed_per_part.append(1)
        elif isinstance(part, _NativeVar) and part.ndim == 0:
            return "subview"
        elif isinstance(part, _owner.np.ndarray) and part.ndim == 0:
            return "subview"
        else:
            has_advanced = True
            c = _advanced_index_consumed_dims(part)
            consumed_total += c
            consumed_per_part.append(c)

    if ellipsis_count > 1:
        return "subview"

    axis = 0
    expanded = max(0, ndim - consumed_total)
    for part, c in zip(parts, consumed_per_part):
        if part is Ellipsis:
            axis += expanded
        elif isinstance(part, slice):
            if axis < ndim and not _is_noop_full_slice(part, int(shape[axis])):
                return "subview"
            axis += 1
        else:
            axis += c
    return "advanced" if has_advanced else "full_range"


def _commit_grad_indexed_assignment(self, slices, value, *, orig_setitem=None):
    recv = _inplace_view_input(self)
    if recv is not self:
        slices = _normalize_slice_bounds_once(slices)
        kind = _classify_indexed_assignment(self, slices)
        return _ip(
            self,
            recv.setitem(slices, value),
            preserve_storage=True,
            defer_self_rebase=(kind == "subview"),
        )
    if orig_setitem is not None:
        return orig_setitem(self, slices, value)
    return self.assign(self.setitem(slices, value))


def _inplace_view_input(self):
    if _owner.jt.flags.no_grad:
        return self
    rebased = self._inplace_view_receiver()
    return self if rebased is None else rebased


def _ip(self, value, preserve_storage=False, *, fresh_result=False,
        fresh_basic_result=False, defer_self_rebase=False):
    _sd_ip = getattr(self, "__dict__", None)
    if _sd_ip and "_jt_widen_f64_src" in _sd_ip:
        _sd_ip.pop("_jt_widen_f64_src", None)
    unsafe_owner = _sd_ip.get("_torch_unsafe_view_owner") if _sd_ip else None
    if (unsafe_owner is not None
            and not _owner.jt.flags.no_grad and isinstance(value, _NativeVar)
            and (self.requires_grad or value.requires_grad)):
        if (_owner.jt.core._state_capture_active()
                or _owner.jt.core.graph_capture_active()
                or bool(getattr(_owner.jt.flags, "keep_graph", 0))):
            raise RuntimeError(
                "differentiable unsafe-view in-place write during graph/step capture is unsupported"
            )
    if getattr(self, "_is_meta", False):
        # The native write primitive validates metadata and increments the
        # version without allocating data. It never turns a real CPU Var into
        # a purported meta tensor or reads an initializer's values.
        if not isinstance(value, _NativeVar):
            raise TypeError("meta in-place writes require a tensor expression")
        if (not _owner.jt.flags.no_grad
                and (self.requires_grad or value.requires_grad)
                and getattr(value, "_is_meta", False)):
            if tuple(self.shape) != tuple(value.shape):
                raise RuntimeError("Meta assignment requires matching shapes")
            if _jittor_dtype_name(self.dtype) != _jittor_dtype_name(value.dtype):
                raise RuntimeError("Meta assignment requires matching dtypes")
            self._check_inplace_autograd()
            if self.requires_grad:
                if self.is_leaf:
                    raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
                if self._view_base_is_trainable_leaf():
                    raise RuntimeError("a view of a leaf Variable that requires grad is being used in an in-place operation.")
        else:
            self._copy_into(value)
            return self
    self._check_inplace_autograd()
    data_owner = getattr(self, "_torch_data_owner", None)
    if ((data_owner is not None or unsafe_owner is not None)
            and not getattr(self, "_is_meta", False)
            and not _owner.jt.flags.no_grad and isinstance(value, _NativeVar)
            and (self.requires_grad or value.requires_grad)):
        # Store into the shared allocation and give the history to the alias.
        # Rebinding its owner would attach this history to the parameter/base.
        if data_owner is not None:
            data_owner.sync(False, False)
            _owner.jt.core._preserve_step_readers([data_owner])
        return _copy_(self, value)
    has_live_alias = self._shares_autograd_version()
    needs_storage = (
        preserve_storage
        or data_owner is not None
        or unsafe_owner is not None
        or has_live_alias
        or self._is_view()
        or bool(self._mem_ptr_now)
        or (_owner.jt.flags.no_grad and self.requires_grad and not self.is_leaf)
    )
    if needs_storage:
        if self.requires_grad and not _owner.jt.flags.no_grad:
            if self.is_leaf:
                raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
            if self._view_base_is_trainable_leaf():
                raise RuntimeError("a view of a leaf Variable that requires grad is being used in an in-place operation.")
        if _copy_detached_storage(self, value, fresh_result=fresh_result,
                                  fresh_basic_result=fresh_basic_result):
            return self
        if ((has_live_alias or (preserve_storage and self._mem_ptr_now))
                and not getattr(self, "_is_meta", False)
                and not self._is_view()
                and not _owner.jt.flags.no_grad and isinstance(value, _NativeVar)
                and (self.requires_grad or value.requires_grad)
                and tuple(self.shape) == tuple(value.shape)
                and _jittor_dtype_name(self.dtype) == _jittor_dtype_name(value.dtype)
                and not (_owner.jt.core._state_capture_active()
                         or _owner.jt.core.graph_capture_active()
                         or bool(getattr(_owner.jt.flags, "keep_graph", 0)))):
            # Rebinding an unmaterialized holder strands pending detach()
            # aliases on the old graph. Establish their shared storage first.
            if not self._mem_ptr_now:
                self.sync(False, False)
            src = value.clone() if (value is self or (value._mem_ptr_now and value._mem_ptr_now == self._mem_ptr_now)) else value
            self._validate_copy_from(src)
            result = _DataAliasCopy()(self, src)
            self._update_copy_result(result)
            self.__dict__["_torch_unwrap_alias_copy_id"] = int(self.id)
            return self
    # Keep the RHS graph through an in-place operation. start_grad() on an
    # already connected result would replace its graph with a fresh leaf.
    if _assign_data_owner(self, value):
        return self
    target = self
    # A frozen tensor stays frozen unless the written value requires grad.
    was_trainable = bool(target.requires_grad)
    # Torch then makes the target a non-leaf (`out = zeros(); out.index_add_(0, i, h)`
    # must backpropagate into `h`). A value built under no_grad is stop-grad,
    # so the frozen-under-no_grad case above is unaffected. Read before the
    # assignment, which hands the target's flags over to the value's Var.
    gains_grad = (not was_trainable and isinstance(value, _NativeVar)
                  and not value.is_stop_grad() and bool(value.requires_grad))
    if getattr(target, "_is_meta", False) and not target._is_view():
        staged_meta = value.clone()
        if was_trainable and not staged_meta.requires_grad:
            staged_meta = _CopyGradAnchor()(target, staged_meta)
        target._update_copy_result(staged_meta)
    elif gains_grad and (target.is_stop_grad() or target._is_view()):
        # A detached/clone reset has a permanent stop-grad bit. Native assign
        # copies that old bit into the replacement and irreversibly releases
        # the RHS graph before the descriptor below can clear disabled-grad.
        # A live view must also propagate the RHS edge through its frozen
        # base and sibling refresh, including reversible requires_grad_(False).
        # _update selects that existing native writeback path explicitly.
        target._update(value)
    elif defer_self_rebase:
        target._assign_indexed_view(value)
    else:
        target.assign(value)
    if was_trainable and target.is_stop_grad():
        target.start_grad()
    elif gains_grad and not target.is_stop_grad():
        # The native setter only clears the reversible requires-grad-disabled
        # bit here (the Var is not stop-grad), so the graph edge is kept; the
        # Python property would also register a non-leaf as a backward leaf.
        _context = get_install_context(_owner.jt)
        _context.state["tensor_native_api"]["_native_requires_grad"].__set__(target, True)
    elif not was_trainable and not target.is_stop_grad():
        # A no-grad store must preserve a reversible freeze, including the
        # source from which a recorded view inherits its existing history.
        # Permanent stop_grad would release that producer after execution.
        _context = get_install_context(_owner.jt)
        _context.state["tensor_native_api"]["_native_requires_grad"].__set__(target, False)
    return self


@_owner.no_grad()
def _optimizer_update(self, value):
    # Optimizers write values without building an autograd edge. Reuse the
    # same storage, pending-reader and version rules as public in-place ops.
    if (_OPTIMIZER_WRITES[0] and isinstance(value, _NativeVar)
            and self._mem_ptr_now and self._mem_ptr_now == value._mem_ptr_now
            and self.shape == value.shape and self.dtype == value.dtype
            and self._storage_is_contiguous() and value._storage_is_contiguous()):
        from jittor._runtime import step_capture
        if not step_capture.active():
            # Fused optimizers have already written into these buffers.
            # The group scope resolved their readers and all RHS outputs;
            # do not materialize each output again through the generic
            # view-write path. The native store still validates aliases
            # and advances their shared mutation/version bookkeeping.
            self._copy_into(value, False)
            return self
    return _ip(self, value, preserve_storage=True)


class _CopyGradAnchor(_owner.jt.Function):
    """Attach a zero-gradient edge to a overwritten differentiable view without mutating bytes."""

    def execute(self, destination, source):
        out = source.copy()
        out.start_grad()
        return out

    def grad(self, gradient):
        if getattr(gradient, "_is_meta", False):
            return gradient * 0.0, gradient
        return _owner.jt.zeros_like(gradient), gradient


def _check_saved_meta_index_versions(saved_indices):
    for idx_var, saved_ver, _, _ in saved_indices:
        cur_ver = int(idx_var._version)
        if cur_ver != saved_ver:
            raise RuntimeError(
                "one of the variables needed for gradient computation has been modified "
                f"by an inplace operation: tensor at version {cur_ver}; expected version {saved_ver} instead."
            )


class _MetaMaskedDstEdge(_owner.jt.Function):
    """Destination backward edge for meta masked assignment."""

    def __init__(self, saved_indices=()):
        super().__init__()
        self._saved_indices = saved_indices or ()

    def execute(self, destination):
        out = destination.clone()
        out.start_grad()
        return out

    def grad(self, gradient):
        _check_saved_meta_index_versions(self._saved_indices)
        return gradient * 1.0


class _MetaMaskedRhsEdge(_owner.jt.Function):
    """RHS backward edge for meta masked assignment (evaluated only when RHS grad is demanded)."""

    def __init__(self, dst_shape, dst_dtype, saved_indices=()):
        super().__init__()
        self._dst_shape = tuple(int(d) for d in dst_shape)
        self._dst_dtype = dst_dtype
        self._saved_indices = saved_indices or ()

    def execute(self, source):
        self._src_shape = tuple(int(d) for d in source.shape)
        self._src_dtype = source.dtype
        self._src_is_meta = bool(getattr(source, "_is_meta", False))
        torch = get_install_context(_owner.jt).target_namespace
        out = torch.empty(
            self._dst_shape,
            dtype=getattr(torch, _jittor_dtype_name(self._dst_dtype), torch.float32),
            device="meta",
        )
        out.start_grad()
        return out

    def grad(self, gradient):
        _check_saved_meta_index_versions(self._saved_indices)
        if any(is_meta and is_mask for _, _, is_meta, is_mask in self._saved_indices):
            raise NotImplementedError(
                "The register_meta function for torch.nonzero() raises unimplemented by default, "
                "as a correct data-independent meta output shape cannot be determined."
            )
        if not self._src_is_meta:
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")
        return (gradient.sum() * 0.0).cast(self._src_dtype).broadcast(self._src_shape)


class _DataAliasCopy(_owner.jt.Function):
    """Write shared data bytes while giving only the returned alias an edge."""

    def execute(self, destination, source):
        # The temporary data alias has its own mutation counter. The public
        # destination records the one logical write when its graph is rebound;
        # the Parameter owner keeps its storage, leaf and independent counter.
        output = destination._storage_data_alias()
        with _owner.jt.no_grad():
            if not output._copy_view_into(source):
                output._copy_into(source)
        # A detached storage output is intentionally stopped. Activate this
        # output before the native Function tapes it, as the existing Torch
        # custom-Function bridge does for detached forward returns. The tape
        # then supplies the real source edge through grad(), not a leaf flag.
        output.start_grad()
        return output

    def grad(self, gradient):
        if getattr(gradient, "_is_meta", False):
            return gradient * 0.0, gradient
        return _owner.jt.zeros_like(gradient), gradient


def _optimizer_update_many(targets, values):
    """Commit a fused update with one Python/native boundary and grad scope.

    Keep custom tensor writers and capture on their ordinary path. The native
    helper accepts only already-materialized aliases, and still performs the
    same reader preservation, alias checks and version writes as _copy_into.
    """
    from jittor._runtime import step_capture
    if not _OPTIMIZER_WRITES[0] or step_capture.active():
        return False
    if type(targets) is not list:
        targets = list(targets)
    if type(values) is not list:
        values = list(values)
    writers = _owner.jt.core._try_optimizer_writers(
        targets, _optimizer_update, _BATCH_WRITE_PROTOCOL)
    if writers is None:
        if any(getattr(type(target), '_optimizer_update', None) is not _optimizer_update
               for target in targets):
            return False
    elif not writers:
        return False
    with _owner.jt.no_grad():
        return _owner.jt.core._commit_shared_updates(targets, values)


_BATCH_WRITE_PROTOCOL = (
    _optimizer_update_many, _optimizer_update_many.__code__,
    (("type", type), ("getattr", getattr), ("any", any)),
)


def _optimizer_write_batch(targets, values):
    from jittor._runtime import step_capture
    if step_capture.active() or step_capture.tracing():
        return False
    with _optimizer_write_scope():
        return _optimizer_update_many(targets, values)


_optimizer_update._batch_commit = _optimizer_write_batch


def _copy_(self, other, non_blocking=False):
    if type(non_blocking) is not bool:
        raise TypeError(
            "copy_(): argument 'non_blocking' must be bool, not %s"
            % type(non_blocking).__name__
        )
    if getattr(self, "_torch_wrapper_meta", None) is not None:
        from ...wrapper_subclass import _w_copy_
        return _w_copy_(self, other, non_blocking=non_blocking)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        args = (self, other, True) if non_blocking else (self, other)
        handled, result = _dispatch_inplace("copy_", "default", args)
        if handled:
            return result
    if (_CUDA_FAST_COPY is not None and isinstance(other, _NativeVar)):
        in_replay = bool(getattr(_GRAPH_REPLAY_STATE, "stack", ()))
        if not in_replay:
            if _CUDA_FAST_COPY(self, other, non_blocking):
                return self
        elif (not _owner.jt.flags.keep_graph
                and getattr(self, "placement_backend", None) != getattr(other, "placement_backend", None)):
            # Cross-device host<->device copy during GraphReplay eager warm-up:
            # record the barrier so replay declines capture, but still run the
            # direct pinned async DMA instead of falling back to blocking .to().
            if _CUDA_FAST_COPY(self, other, non_blocking):
                _owner.jt.graph_replay_barrier("an in-place storage update requires step capture")
                return self
    # Preserve no-grad alias diagnostics before the generic leaf checks.
    # All checks still precede constructing or storing a result.
    self._check_inplace_autograd()
    if (_owner.jt.compiler.has_rocm and _owner.jt.flags.no_grad and isinstance(other, _NativeVar)
            and not self._mem_ptr_now and self._producer_name() == "empty"
            and self.shape == other.shape and self.dtype == other.dtype
            and self.placement_backend > 0 and self.placement_backend == other.placement_backend
            and self.device_id == other.device_id and self.numel() > 0):
        # Prepare an unallocated destination and its source together. Use the
        # same physical/logical storage writers as the generic in-place path.
        from jittor._runtime import step_capture
        if (not getattr(_GRAPH_REPLAY_STATE, "stack", ()) and not step_capture.tracing()
                and not _owner.jt.core.graph_capture_active()):
            _owner.jt.sync([self, other], False, False)
            if self._mem_ptr_now and other._mem_ptr_now:
                if not self._copy_view_into(other):
                    self._copy_into(other, False)
                return self
    if not _owner.jt.flags.no_grad and self.requires_grad:
        if self.is_leaf:
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        if self._view_base_is_trainable_leaf():
            raise RuntimeError("a view of a leaf Variable that requires grad is being used in an in-place operation.")
    src = other if isinstance(other, _NativeVar) else _owner.jt.array(other)
    if hasattr(self, "dtype") and _jittor_dtype_name(src.dtype) != _jittor_dtype_name(self.dtype):
        src = src.cast(_jittor_dtype_name(self.dtype))
    # torch's `copy_` is in place: the destination keeps its own device, and a
    # cross-device copy is a transfer. jittor's `assign` (what `_ip` uses for
    # every `x.foo_()`) writes x's values into *y's* storage and then aliases
    # the two, so `dst.copy_(host_src)` left `dst` reporting the host device.
    # vLLM-Omni's PinnedModuleStager builds device storages and fills them from
    # CPU masters that way; every parameter then came back as a host tensor and
    # the encoder's `load_to_device()` guard fired. Materialize the source on
    # the destination's device first.
    destination = getattr(self, "device", None)
    if destination is not None and str(destination).split(":")[0] in ("cpu", "cuda", "npu"):
        if src.device != destination:
            src = src.to(destination)
    if tuple(src.shape) != tuple(self.shape):
        if len(src.shape) > len(self.shape) or any(
                source not in (1, target)
                for source, target in zip(reversed(src.shape), reversed(self.shape))):
            raise RuntimeError("copy_ source shape cannot broadcast to destination shape")
        src = src.broadcast(self.shape)
    if _maybe_overlapping_view(self):
        if self is other:
            return self
        if isinstance(other, _NativeVar) and _tensors_share_storage(self, other):
            raise RuntimeError("unsupported operation: input and output tensors overlap")
        return _write_overlapping_view(self, src)
    # Use the shared graph's existing Function/tape and actual destination
    # allocation. The overwritten destination receives a zero derivative;
    # the source receives the real incoming gradient, including broadcasting.
    if not _owner.jt.flags.no_grad and (self.requires_grad or src.requires_grad):
        unsafe_owner = getattr(self, "_torch_unsafe_view_owner", None)
        if unsafe_owner is not None:
            if (_owner.jt.core._state_capture_active()
                    or _owner.jt.core.graph_capture_active()
                    or bool(getattr(_owner.jt.flags, "keep_graph", 0))):
                raise RuntimeError(
                    "differentiable unsafe-view in-place write during graph/step capture is unsupported"
                )
        if getattr(self, "_is_meta", False):
            src_meta = src if getattr(src, "_is_meta", False) else src.to("meta")
            anchor_src = _inplace_view_input(self)
            staged = _CopyGradAnchor()(anchor_src, src_meta.clone()) if self.requires_grad else src_meta.clone()
            return _ip(self, staged, preserve_storage=True)
        if unsafe_owner is not None:
            unsafe_owner.sync(False, False)
            self.sync(False, False)
            _owner.jt.core._preserve_step_readers([unsafe_owner, self])
        self._validate_copy_from(src)
        if self._is_view():
            anchor_src = _inplace_view_input(self)
            staged = _CopyGradAnchor()(anchor_src, src.clone()) if self.requires_grad else src.clone()
            self._update_copy_result(staged)
        else:
            result = _DataAliasCopy()(self, src.clone())
            self._update_copy_result(result)
        return self
    return _ip(self, src, preserve_storage=True)


_STREAM_TYPE = None


def _record_stream(self, stream):
    global _STREAM_TYPE
    stream_type = _STREAM_TYPE
    if stream_type is None:
        from ..cuda.api import _Stream as stream_type
        _STREAM_TYPE = stream_type
    if not isinstance(stream, stream_type):
        raise TypeError("record_stream expects a torch.cuda.Stream")
    if getattr(self, "_is_meta", False):
        return None
    d = getattr(self, "__dict__", None)
    if d and d.get("_jittor_torch_meta"):
        return None
    pb = self.placement_backend
    if pb > 0:
        dev_idx = int(self.device_id)
        if dev_idx < 0:
            raise RuntimeError("record_stream requires a valid accelerator device index")
    elif pb == 0:
        return None
    else:
        dev = _device(self)
        if dev.type not in ("cuda", "npu"):
            return None
        dev_idx = dev.index
        if dev_idx is None or dev_idx < 0:
            raise RuntimeError("record_stream requires a valid accelerator device index")
    s_idx = stream._device_index()
    if s_idx != dev_idx:
        raise RuntimeError("record_stream stream and tensor devices differ")
    # Record that `stream` (including the default/PTDS stream when handle==0)
    # is using this tensor's storage so SFRLAllocator defers block recycling
    # behind per-stream GPU completion events instead of reusing live memory.
    handle = int(getattr(stream, "cuda_stream", 0) or 0)
    if _CUDA_RECORD_VAR_STREAM is not None:
        _CUDA_RECORD_VAR_STREAM(self, handle)
    elif handle:
        if _CUDA_COMPUTE_WAIT_USER_STREAM is not None:
            _CUDA_COMPUTE_WAIT_USER_STREAM(s_idx, handle)
        else:
            _owner.jt.sync_all(True)
    return None


def _norm_size(args):
    # torch allows new_ones(2,3), new_ones((2,3)), or new_ones(<NanoVector/Size>)
    # -- unwrap any single iterable that isn't itself a scalar int/Var.
    if len(args) == 1 and not isinstance(args[0], (int, _owner.jt.Var)) \
            and hasattr(args[0], "__len__"):   # tuple/list/NanoVector/Size
        args = tuple(args[0])
    # torch accepts 0-d int Vars / numpy ints as sizes (e.g. longformer computes
    # dims via torch.div); jittor's factories need plain ints -- coerce.
    return tuple(int(s.item()) if isinstance(s, _owner.jt.Var) else int(s) for s in args)


def _resolve_size(size, kw):
    # torch allows new_ones(2,3), new_ones((2,3)) AND the keyword form
    # new_ones(size=(2,3)) (used by longformer's new_ones(size=mask.size())).
    if not size and "size" in kw:
        return (kw["size"],)
    return size


def _new_finish(v, device=None, requires_grad=False, *, fresh_leaf=False):
    if _owner._device_is_cpu(device):
        v = _owner._make_cpu_resident(v)
    elif _owner._device_is_cuda(device):
        if v.placement_backend < 0:
            _owner._set_use_cuda()
        v = _owner._make_cuda_resident(v, force=True, device=device)
    # new_* factories create detached leaves independently of the source's
    # gradient policy. Native empty() is a trainable leaf by default, unlike
    # Torch's new_empty(); leaving it so rejects DropPath's bernoulli_().
    # Fresh inputless creation ops (empty/zeros/ones/full) can stop_grad()
    # directly instead of wrapping in a clone op via detach(), preserving
    # EmptyOp identity for deferred in-place writes (e.g. DropPath).
    if requires_grad:
        v = v.detach()
        v.requires_grad_(True)
        _owner._torch_register_leaf(v)
    elif fresh_leaf:
        v.stop_grad()
    else:
        v = v.detach()
    return v


def _new_scope(self, device):
    from ...frontend import tensor_frontend
    context = get_install_context(_owner.jt)
    return tensor_frontend(context.target_namespace.Var, device=device, like=self)


def _new(self, *args, device=None):
    target = get_install_context(_owner.jt).target_namespace
    device = self.device if device is None else target.device(device)
    if device.type != self.device.type:
        raise RuntimeError(f"Expected a {self.device.type} device for Tensor.new, got {device}")
    if len(args) == 1 and isinstance(args[0], _NativeVar):
        other = args[0]
        if other.dtype != self.dtype or other.device != device:
            raise TypeError("Tensor.new expects a tensor with matching dtype and device")
    return target.Var(*args, dtype=self.dtype, device=device)


def _new_ones(self, *size, dtype=None, device=None, requires_grad=False, **kw):
    dt = _dtype_arg(dtype, "new_ones") if dtype is not None else _jittor_dtype_name(self.dtype)
    shp = _norm_size(_resolve_size(size, kw))
    with _new_scope(self, device):
        if requires_grad:
            out = _owner.jt.ones(shp, dt)
        else:
            with _owner.jt.no_grad():
                out = _owner.jt.ones(shp, dt)
        return _new_finish(out, device, requires_grad, fresh_leaf=True)


def _resolve_new_cuda_dev_id(self, device):
    if device is None:
        pb = self.placement_backend
        if (pb == 1 and self.location() != "cpu") or (
            pb < 0 and _owner.jt.flags.use_cuda and not _owner._var_is_cpu_resident(self)
        ):
            dev_id = int(self.device_id)
            return -1 if dev_id < 0 else dev_id
        return None
    if isinstance(device, _owner.device):
        if device.type == "cuda":
            return -1 if device.index is None else int(device.index)
        return None
    if type(device) is str:
        if device == "cuda":
            return -1
        if device.startswith("cuda:"):
            idx_s = device[5:]
            if idx_s.isdigit():
                return int(idx_s)
    return None


def _new_zeros(self, *size, dtype=None, device=None, requires_grad=False, **kw):
    dt = _dtype_arg(dtype, "new_zeros") if dtype is not None else _jittor_dtype_name(self.dtype)
    if (_CUDA_FAST_ZEROS is not None and _owner.jt.flags.use_cuda and not requires_grad
            and (not kw or (len(kw) == 1 and "size" in kw))
            and not getattr(self, "_is_meta", False)
            and not getattr(_GRAPH_REPLAY_STATE, "stack", ())
            and not _step_capture.active()
            and not _owner.jt.flags.keep_graph
            and not _owner.jt.core.graph_capture_active()):
        dev_id = _resolve_new_cuda_dev_id(self, device)
        if dev_id is not None:
            shp = _norm_size(_resolve_size(size, kw))
            if shp:
                out = _CUDA_FAST_ZEROS(
                    shp, dt, get_install_context(_owner.jt).target_namespace.Var, dev_id
                )
                if out is not None:
                    return out
    shp = _norm_size(_resolve_size(size, kw))
    with _new_scope(self, device):
        if requires_grad:
            out = _owner.jt.zeros(shp, dt)
        else:
            with _owner.jt.no_grad():
                out = _owner.jt.zeros(shp, dt)
        return _new_finish(out, device, requires_grad, fresh_leaf=True)


def _new_full(self, size, fill_value, dtype=None, device=None, requires_grad=False, **kw):
    dt = _dtype_arg(dtype, "new_full") if dtype is not None else _jittor_dtype_name(self.dtype)
    # size may be a tuple/list/torch.Size OR a jittor NanoVector (e.g. from
    # x.new_full(x.shape, v)); both are iterable with __len__.
    shp = tuple(int(s) for s in size) if hasattr(size, "__len__") else (int(size),)
    with _new_scope(self, device):
        if requires_grad:
            out = _owner.jt.full(shp, fill_value, dt)
        else:
            with _owner.jt.no_grad():
                out = _owner.jt.full(shp, fill_value, dt)
        return _new_finish(out, device, requires_grad, fresh_leaf=True)


def _new_empty(self, *size, dtype=None, device=None, requires_grad=False, **kw):
    dt = _dtype_arg(dtype, "new_empty") if dtype is not None else _jittor_dtype_name(self.dtype)
    if (_CUDA_FAST_EMPTY is not None and _owner.jt.flags.use_cuda and not requires_grad
            and (not kw or (len(kw) == 1 and "size" in kw))
            and not getattr(self, "_is_meta", False)
            and not getattr(_GRAPH_REPLAY_STATE, "stack", ())
            and not _step_capture.active()
            and not _owner.jt.flags.keep_graph
            and not _owner.jt.core.graph_capture_active()):
        dev_id = _resolve_new_cuda_dev_id(self, device)
        if dev_id is not None:
            shp = _norm_size(_resolve_size(size, kw))
            if shp:
                out = _CUDA_FAST_EMPTY(
                    shp, dt, get_install_context(_owner.jt).target_namespace.Var, dev_id
                )
                if out is not None:
                    return out
    shp = _norm_size(_resolve_size(size, kw))
    with _new_scope(self, device):
        if requires_grad:
            out = _owner.jt.empty(shp, dt)
        else:
            with _owner.jt.no_grad():
                out = _owner.jt.empty(shp, dt)
        return _new_finish(out, device, requires_grad, fresh_leaf=True)


def _coerce_new_tensor_data(v):
    if isinstance(v, _owner.jt.Var):
        return v.item() if v.numel() == 1 else v.tolist()
    if isinstance(v, (list, tuple)):
        return [_coerce_new_tensor_data(e) for e in v]
    return v


def _new_tensor(self, data, dtype=None, device=None, requires_grad=False, **kw):
    dt = _dtype_arg(dtype, "new_tensor") if dtype is not None else _jittor_dtype_name(self.dtype)
    # torch's new_tensor accepts a python list whose elements are 0-d tensors
    # (e.g. centernet_update_head builds start_coord_pre_level by accumulating
    # `_start = _start + batch * area_per_level[level]`, where the indexed term
    # is a scalar). jittor has no 0-d tensors, so those scalars are [1] Vars and
    # jt.array([int, Var, Var, ...]) raises "inhomogeneous shape". Coerce any
    # numel-1 Var element to a python number first so the list is homogeneous.
    if isinstance(data, (list, tuple)):
        data = [_coerce_new_tensor_data(v) for v in data]
    with _new_scope(self, device):
        return _new_finish(_owner.jt.array(data).cast(dt), device, requires_grad)


def _clamp(input, min=None, max=None, min_v=None, max_v=None, *, out=None):
    from .clamp_api import clamp_functional
    return clamp_functional(input, min=min, max=max, min_v=min_v, max_v=max_v, out=out)


def _comparison_operand(other):
    return isinstance(other, (_NativeVar, bool, int, float, complex,
                              _owner.np.number, _owner.np.bool_))


def _torch_eq(input, other, *, out=None):
    if not _comparison_operand(other):
        raise TypeError("eq(): other must be a Tensor or Number, not " + type(other).__name__)
    res = _binary_native('__eq__', input, other)
    if out is not None:
        out.assign(res.cast(out.dtype))
        return out
    return res


def _torch_ne(input, other, *, out=None):
    if not _comparison_operand(other):
        raise TypeError("ne(): other must be a Tensor or Number, not " + type(other).__name__)
    if (input is other and isinstance(input, _NativeVar)
            and (input.dtype.is_float() or input.dtype.is_int() or input.dtype.is_bool())):
        # ne(x, x) is exactly isnan(x) for a real tensor, including infinities
        # and signed zeros. Reuse the canonical device predicate instead of
        # building subtraction and duplicate NaN-classification graphs.
        # Other holders use the native elementwise comparison below.
        with _new_scope(input, None):
            res = _owner.jt.isnan(input)
        if out is not None:
            out.assign(res.cast(out.dtype))
            return out
        return res
    # Arithmetic emulation overflows at the minimum signed integer and
    # allocates intermediate scalar tensors. The native predicate compares
    # values directly, retaining its frontend and placement policies.
    if type(other) in (bool, int, float) and other == 0:
        # Zero is exact in every numeric dtype; no promoted scalar is needed
        # for the truth conversion used by all/any and mask construction.
        res = _binary_native('__ne__', input, other)
        if out is not None:
            out.assign(res.cast(out.dtype))
            return out
        return res
    context = get_install_context(_owner.jt)
    dtype = _owner._dtype_to_str(context.target_namespace.result_type(input, other))
    a = input
    if isinstance(other, _NativeVar):
        b = other
        # Torch permits a CPU scalar tensor beside an accelerator tensor.
        if a.device != b.device and (a.ndim == 0 or b.ndim == 0):
            if a.ndim == 0 and b.ndim != 0:
                a = a.to(device=b.device)
            elif b.ndim == 0 and a.ndim != 0:
                b = b.to(device=a.device)
    else:
        with _new_scope(input, None):
            if isinstance(other, (int, _owner.np.integer)) and not isinstance(other, bool):
                # Cast an exact integer tensor to retain Torch's wrapping
                # scalar conversion for narrow integer operands.
                b = _owner.jt.array(int(other))
            else:
                b = _owner.jt.array(other, dtype=dtype)
    if _jittor_dtype_name(a.dtype) != dtype:
        a = a.cast(dtype)
    if _jittor_dtype_name(b.dtype) != dtype:
        b = b.cast(dtype)
    res = _binary_native('__ne__', a, b, context.state["tensor_native_api"])
    if out is not None:
        out.assign(res.cast(out.dtype))
        return out
    return res


def _nonzero(self, as_tuple=False, **kw):
    if self._is_meta:
        from ...wrapper_subclass import dispatch_torch_dispatch
        handled, result = dispatch_torch_dispatch("nonzero", (self,))
        if handled:
            return result
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _native_nonzero = _native['_native_nonzero']
    if self.ndim == 0:
        # PyTorch treats a scalar as a single position for tuple indices, but
        # the matrix form retains the scalar's zero-dimensional coordinate.
        flat = _native_nonzero(self.reshape(1)).int64()
        if as_tuple:
            return (flat.reshape(-1),)
        return flat[:, :0]
    idx = None
    if (_owner.jt.flags.keep_graph == 2 and self.placement_backend == 1
            and _jittor_dtype_name(self.dtype) == "bool"):
        from jittor._runtime.step_capture import guarded_array

        # Python may use the coordinates themselves for branches and slice
        # bounds. An extent guard alone cannot establish that they are stable.
        # Fold small, pure masks during tracing under the same storage-version
        # guards used for scalar shape reads.
        mask = guarded_array(self)
        if mask is not None:
            idx = _context.target_namespace.tensor(
                _owner.np.argwhere(mask), dtype=_context.target_namespace.int64, device=self.device)
    if (idx is None and not as_tuple and _owner.jt.flags.no_grad
            and self.ndim == 1 and self.placement_backend in (1, 2)):
        # The tiny-mask cache reads an internal snapshot and constructs a new
        # index array. Keep its tensor type and device consistent with out=.
        with _new_scope(self, None), _internal_numpy_export_scope():
            idx = _try_host_nonzero_1d_bool(self)
    if idx is None:
        idx = _native_nonzero(self)
    if not as_tuple:
        return idx
    # idx is (N, ndim); split into one 1-D index Var per dimension. For a
    # 0/1-D input torch still returns a 1-tuple of the flat indices.
    ndim = idx.shape[1] if idx.ndim == 2 else 1
    if idx.ndim != 2:
        return (idx.reshape(-1),)
    return tuple(idx[:, d] for d in range(ndim))


def _element_size(self):
    _context = get_install_context(_owner.jt)
    return _DTYPE_BYTES.get(_jittor_dtype_name(self.dtype), 4)


def _storage_dsize(var):
    return _DTYPE_BYTES.get(_jittor_dtype_name(var.dtype), 4)


class _Storage:
    def __init__(self, var):
        self._var = var
    def data_ptr(self):
        """Address of the allocation's first element, as torch reports it.

        torch's contract is ``tensor.data_ptr() == storage().data_ptr() +
        storage_offset() * element_size``. safetensors' shared-weight
        detection compares the two pointers (`_is_complete`) and refuses to
        save a tied model when they disagree, so Python object identity is
        not a usable stand-in: distinct views of one allocation have
        different ``id()`` values but must report the same storage address,
        and a contiguous tensor's two pointers must be equal.
        """
        _owner.jt.graph_replay_barrier(
            "Tensor.storage().data_ptr exposes storage to an external consumer")
        pointer = _api_data_ptr(self._var)
        return pointer - int(self._var._storage_offset()) * _storage_dsize(self._var)
    def size(self):
        return int(self._var.numel())
    def nbytes(self):
        """Logical backing capacity shared by every physical storage view.

        A prefix, interior or empty view retains the whole backing allocation.
        Use its native byte extent, not view reach or a dtype-rounded element
        count: a detached int16 view may still own a five-byte uint8 storage.
        """
        return int(self._var._physical_storage_nbytes())
    def _root_var(self):
        cur = self._var
        seen = set()
        while isinstance(cur, _NativeVar) and id(cur) not in seen:
            seen.add(id(cur))
            phys_fn = getattr(cur, "_storage_view_is_physical", None)
            if callable(phys_fn) and not bool(phys_fn()):
                break
            base_fn = getattr(cur, "_storage_view_base_object", None) or getattr(cur, "_view_base_object", None)
            base = base_fn() if callable(base_fn) else None
            if base is None or base is cur:
                break
            cur = base
        return cur
    def _flat_var(self):
        cur = self._root_var()
        flat_fn = getattr(cur, "_storage_flat_view", None)
        if callable(flat_fn):
            from ...frontend import tensor_frontend
            with tensor_frontend(type(cur), like=cur):
                return flat_fn()
        return cur
    @property
    def device(self):
        return self._var.device
    def cpu(self):
        return _Storage(self._flat_var().cpu())
    def cuda(self, device=None, non_blocking=False):
        return _Storage(self._flat_var().cuda(device=device, non_blocking=non_blocking))
    def to(self, *args, **kwargs):
        return _Storage(self._flat_var().to(*args, **kwargs))


def _dense_arithmetic_operand(other):
    if isinstance(other, _NativeVar):
        return other
    from ..numerical.sparse import _SparseCOO
    return other.to_dense() if isinstance(other, _SparseCOO) else other


def _dispatch_scaled_binary(name, fn, input, other, alpha, out):
    if not (_active_threads or getattr(type(input), "_torch_wrapper_protocol_installed", False)
            or getattr(type(other), "_torch_wrapper_protocol_installed", False)):
        return False, None
    from ...wrapper_subclass import dispatch_public_op
    kwargs = {} if alpha == 1 else {"alpha": alpha}
    if out is not None:
        kwargs["out"] = out
    return dispatch_public_op(name, (input, other), kwargs, fn)


def _add(input, other, *, alpha=1, out=None):
    if (_active_threads or type(input) is not _owner._DENSE_TYPE
            or (type(other) is not _owner._DENSE_TYPE and type(other) not in (int, float))):
        handled, result = _dispatch_scaled_binary("add", _add, input, other, alpha, out)
        if handled:
            return result
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd("add", out, inputs=(input, other))
    input = _dense_arithmetic_operand(input)
    other = _dense_arithmetic_operand(other)
    _check_meta_binary_devices(input, other)
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _native_add = _native['_native_add']
    if alpha != 1:
        input, other = _scaled_add_operands(input, other, alpha)
    result = input + other if _has_wide_unsigned_operand(input, other) else _native_add(input, other)
    if out is not None:
        return _owner._assign_out(out, result, "add", (input, other))
    return result


def _sub(input, other, *, alpha=1, out=None):
    if (_active_threads or type(input) is not _owner._DENSE_TYPE
            or (type(other) is not _owner._DENSE_TYPE and type(other) not in (int, float))):
        handled, result = _dispatch_scaled_binary("sub", _sub, input, other, alpha, out)
        if handled:
            return result
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd("sub", out, inputs=(input, other))
    input = _dense_arithmetic_operand(input)
    other = _dense_arithmetic_operand(other)
    if _preserve_autocast_arithmetic():
        with _owner.jt.flag_scope(amp_reg=_owner.jt.amp_flags.disabled):
            if alpha != 1:
                input, other = _scaled_add_operands(input, other, alpha)
            result = input - other
    else:
        if alpha != 1:
            input, other = _scaled_add_operands(input, other, alpha)
        result = input - other
    if out is not None:
        return _owner._assign_out(out, result, "sub", (input, other))
    return result


def _invert(self):
    if _jittor_dtype_name(self.dtype) == "bool":
        return self.logical_not()
    return _owner.jt.logical_not(self) if _jittor_dtype_name(self.dtype) == "bool" else (-self - 1)


_DEVICE_SINGLETON_CLS = None
_DEVICE_CPU = None
_DEVICE_META = None
_DEVICE_INDEXED = {}


def _clear_device_singletons():
    global _DEVICE_SINGLETON_CLS, _DEVICE_CPU, _DEVICE_META
    global _PREFLIGHT_ACTIVE_CACHE, _FAST_DATA_VIEW_CLS, _FAST_DATA_OWNER_PROP, _FAST_DATA_0D_PROP
    global _DETACH_CACHE_JT, _DETACH_CACHE_NATIVE, _DETACH_CACHE_STOP_ALWAYS, _EAGER_NORM_FN
    _DEVICE_SINGLETON_CLS = None
    _DEVICE_CPU = None
    _DEVICE_META = None
    _DEVICE_INDEXED.clear()
    _PREFLIGHT_ACTIVE_CACHE = False
    _FAST_DATA_VIEW_CLS = None
    _FAST_DATA_OWNER_PROP = None
    _FAST_DATA_0D_PROP = None
    _DETACH_CACHE_JT = None
    _DETACH_CACHE_NATIVE = None
    _DETACH_CACHE_STOP_ALWAYS = False
    _EAGER_NORM_FN = None
    from .autograd_api import _clear_autograd_state_cache
    _clear_autograd_state_cache()


def _cached_device(kind, index=None):
    global _DEVICE_SINGLETON_CLS, _DEVICE_CPU, _DEVICE_META
    dev_cls = _owner.device
    if _DEVICE_SINGLETON_CLS is not dev_cls:
        _DEVICE_SINGLETON_CLS = dev_cls
        _DEVICE_CPU = dev_cls("cpu")
        _DEVICE_META = dev_cls("meta")
        _DEVICE_INDEXED.clear()
    if index is None:
        if kind == "cpu":
            return _DEVICE_CPU
        if kind == "meta":
            return _DEVICE_META
        return dev_cls(kind)
    key = (kind, index)
    res = _DEVICE_INDEXED.get(key)
    if res is None:
        res = dev_cls(kind, index)
        _DEVICE_INDEXED[key] = res
    return res


def _device(self):
    if getattr(self, "_is_meta", False):
        return _cached_device("meta")
    pb = self.placement_backend
    if pb >= 0:
        if pb == 0:
            return _cached_device("cpu")
        name = "npu" if pb == 2 else "cuda"
        return _cached_device(name, int(self.device_id))
    # Report the Var's ACTUAL memory residency (matches jtorch's C++
    # is_cpu()/device()): a Var built/migrated to host -- e.g. via
    # torch.zeros(device='cpu') or .cpu() -- is "cpu" even while the
    # global use_cuda flag is 1. Only fall back to the global flag when
    # CUDA is on and the Var is genuinely device-resident.
    if (_owner.jt.flags.use_cuda or getattr(_owner.jt.compiler, "has_acl", 0)):
        if _owner._var_is_cpu_resident(self):
            return _cached_device("cpu")
        # The index is the Var's own, not a hardcoded 0: every Var carries
        # the device it lives on.
        idx = getattr(self, "device_id", 0)
        return _cached_device("cuda", int(idx) if idx is not None and idx >= 0 else 0)
    return _cached_device("cpu")


def _var_get_device(self):
    d = _device(self)
    if getattr(d, "type", "cpu") == "cpu":
        return -1
    return int(getattr(d, "index", 0) or 0)


def _is_basic_index(index):
    if isinstance(index, tuple):
        return all(_is_basic_index(item) for item in index)
    if index is None or index is Ellipsis or isinstance(index, slice):
        return True
    return isinstance(index, _owner.numbers.Integral) and not isinstance(index, (bool, _owner.np.bool_))


def _normalize_index_sequence(index):
    # Matches PyTorch's treatSequenceAsTuple (still present in 2.11).
    # This interpretation applies only to the outer, short non-array sequence;
    # lists within an explicit tuple remain individual advanced indices.
    if (isinstance(index, Sequence)
            and not isinstance(index, (tuple, str, bytes)) and len(index) < 32):
        if any(item is None or item is Ellipsis
               or isinstance(item, (_NativeVar, _owner.np.ndarray, Sequence, slice))
               for item in index):
            warnings.warn("Using a non-tuple sequence for multidimensional indexing is deprecated; "
                          "use x[tuple(seq)] instead of x[seq].", UserWarning, stacklevel=3)
            return tuple(index)
    return index



def _drop_trailing_full_slices(data, index):
    """Canonicalize a tensor index without discarding rank validation."""
    if not isinstance(index, tuple) or len(index) < 2:
        return index
    first, rest = index[0], index[1:]
    if isinstance(first, _NativeVar) and rest[-1] is Ellipsis:
        rest = rest[:-1]
    if not all(isinstance(item, slice) and item.start is None
               and item.stop is None and item.step is None for item in rest):
        return index
    if isinstance(first, int) and not isinstance(first, bool):
        if 1 + len(rest) > data.ndim:
            raise IndexError("too many indices for tensor of dimension %d" % data.ndim)
        return index
    if not isinstance(first, _NativeVar):
        return index
    consumed = first.ndim if _jittor_dtype_name(first.dtype) in ("bool", "uint8") else 1
    if consumed + len(rest) > data.ndim:
        raise IndexError("too many indices for tensor of dimension %d" % data.ndim)
    return first


def _align_advanced_index(data, index):
    """Move tensor indices beside the indexed tensor before native dispatch."""
    if isinstance(index, _NativeVar):
        target = data.device
        source = index.device
        # Native Vars spell their logical device as a string. Compare the
        # ordinal as well as the backend, without converting the index dtype.
        if source == target or (isinstance(source, str) and source == str(target)):
            return index
        return index.to(device=target)
    if isinstance(index, tuple):
        return tuple(_align_advanced_index(data, item) for item in index)
    if isinstance(index, list):
        return [_align_advanced_index(data, item) for item in index]
    return index


_VALID_INDEX_VAR_DTYPES = frozenset((
    "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "bool",
))


def _list_has_non_int_index(seq):
    for item in seq:
        if isinstance(item, (list, tuple)):
            if _list_has_non_int_index(item):
                return True
        elif isinstance(item, _NativeVar):
            if _jittor_dtype_name(item.dtype) not in _VALID_INDEX_VAR_DTYPES:
                return True
        elif isinstance(item, _owner.np.ndarray):
            if item.dtype.kind not in ("b", "i", "u"):
                return True
        elif isinstance(item, (float, complex, _owner.np.floating, _owner.np.complexfloating)):
            return True
    return False


def _normalize_getitem_index(data, index, *, scalar_views=False, _nested=False):
    if isinstance(index, (str, bytes)):
        raise TypeError(f"new(): invalid data type '{type(index).__name__}'")
    if isinstance(index, (float, complex, _owner.np.floating, _owner.np.complexfloating)):
        raise IndexError(
            f"only integers, slices (`:`), ellipsis (`...`), None and long or byte "
            f"Variables are valid indices (got {type(index).__name__})"
        )
    if isinstance(index, _NativeVar):
        idx_dt = _jittor_dtype_name(index.dtype)
        if idx_dt not in _VALID_INDEX_VAR_DTYPES:
            raise IndexError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )
        if index.ndim == 0 and getattr(index, "_is_meta", False):
            if idx_dt in _SCALAR_INT_INDEX_DTYPES and not _nested and data.ndim == 0:
                raise IndexError("too many indices for tensor of dimension 0")
            raise RuntimeError("Tensor.item() cannot be called on meta tensors")
    if isinstance(index, _owner.np.ndarray):
        if index.ndim == 0 and getattr(data, "_is_meta", False):
            if index.dtype.kind not in ("b", "i", "u", "f", "c"):
                raise TypeError(
                    f"can't convert np.ndarray of type {index.dtype.type}. "
                    "The only supported types are: float64, float32, float16, "
                    "complex64, complex128, int64, int32, int16, int8, uint8, and bool."
                )
            if not _nested and data.ndim == 0:
                raise IndexError("too many indices for tensor of dimension 0")
            raise RuntimeError("Tensor.item() cannot be called on meta tensors")
        if index.dtype.kind not in ("b", "i", "u", "f"):
            raise IndexError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )
        if index.ndim == 0:
            if index.dtype.kind == "b" or index.dtype == _owner.np.uint8:
                torch = get_install_context(_owner.jt).target_namespace
                return torch.tensor(bool(index.item()), dtype=torch.bool, device=data.device)
            return int(index.item())
        torch = get_install_context(_owner.jt).target_namespace
        if index.dtype.kind == "f":
            return torch.tensor(index.astype(_owner.np.int64), dtype=torch.int64, device=data.device)
        return torch.as_tensor(index, device=data.device)
    if isinstance(index, list) or (_nested and isinstance(index, tuple)):
        if _bool_seq_ndim(index) > 0:
            return _materialize_sequence_index(data, index)
        if isinstance(index, tuple) or _list_has_non_int_index(index):
            return _materialize_sequence_index(data, index)
    if (scalar_views and isinstance(index, _NativeVar) and index.ndim == 0
            and _jittor_dtype_name(index.dtype) in (
                "int8", "int16", "int32", "int64", "uint16", "uint32", "uint64")):
        # Torch treats a scalar integer tensor as a basic index, hence a view.
        # Use the public scalar read so captured steps retain its value guard
        # (or refuse replay), rather than baking an unguarded device value in.
        # bool/uint8 remain masks, and vector indices remain advanced copies.
        value = int(index.item())
        if value > (1 << 63) - 1:
            raise RuntimeError("value cannot be converted to type int64_t without overflow")
        return value
    if isinstance(index, (bool, _owner.np.bool_)):
        torch = get_install_context(_owner.jt).target_namespace
        return torch.tensor(bool(index), dtype=torch.bool, device=data.device)
    if isinstance(index, slice):
        if any(
            b is not None and type(b) is not int
            and (not isinstance(b, _NativeVar) or getattr(b, "_is_meta", False))
            for b in (index.step, index.start, index.stop)
        ):
            return _normalize_slice_bounds_once(index)
        return index
    if isinstance(index, tuple):
        index = _prepare_tuple_index_ltr(data, index)
        return tuple(_normalize_getitem_index(data, item, scalar_views=scalar_views, _nested=True)
                     for item in index)
    return _normalize_scalar_index_once(index)


def _torch_getitem(self, slices):
    if getattr(self, "_torch_wrapper_meta", None) is not None:
        from ...wrapper_subclass import _w_getitem
        return _w_getitem(self, slices)
    if _JT_HOST_TAGS:
        if isinstance(slices, slice):
            st, sp = slices.start, slices.stop
            if id(st) in _JT_HOST_TAGS or id(sp) in _JT_HOST_TAGS:
                new_st, new_sp = st, sp
                if id(st) in _JT_HOST_TAGS:
                    ok_s, vs = _read_host_scalar(st, allow_sync=True)
                    if ok_s and isinstance(vs, int):
                        new_st = vs
                if id(sp) in _JT_HOST_TAGS:
                    ok_e, ve = _read_host_scalar(sp, allow_sync=True)
                    if ok_e and isinstance(ve, int):
                        new_sp = ve
                if new_st is not st or new_sp is not sp:
                    slices = slice(new_st, new_sp, slices.step)
        elif (id(slices) in _JT_HOST_TAGS
                and isinstance(slices, _NativeVar)
                and _jittor_dtype_name(slices.dtype) != "bool"
                and _owner.jt.flags.no_grad
                and self.ndim >= 1
                and slices.ndim == 0):
            ok_k, k_val = _read_host_scalar(slices, allow_sync=_capture_allows_host_eval())
            if ok_k and isinstance(k_val, int) and not isinstance(k_val, bool):
                dim0 = int(self.shape[0])
                if k_val < 0:
                    k_val += dim0
                if 0 <= k_val < dim0:
                    slices = k_val
    if slices is None:
        out = self.unsqueeze(0)
        if _owner._var_has_cpu_residency_hint(self):
            out = _owner._mark_cpu_like(out, self)
        return out
    plain_select = False
    if type(slices) is tuple:
        dim_idx = 0
        none_positions = None
        pure_unsqueeze = True
        ndim = self.ndim
        for item in slices:
            if item is None:
                pos = dim_idx if none_positions is None else dim_idx + len(none_positions)
                if none_positions is None:
                    none_positions = [pos]
                else:
                    none_positions.append(pos)
            elif type(item) is slice and item.start is None and item.stop is None and item.step is None:
                dim_idx += 1
                if dim_idx > ndim:
                    pure_unsqueeze = False
                    break
            else:
                # Leading full slices followed by one built-in integer need
                # neither custom-index coercion nor advanced-mask alignment.
                plain_select = (type(item) is int and none_positions is None
                                and dim_idx + 1 == len(slices) <= ndim)
                pure_unsqueeze = False
                break
        if pure_unsqueeze and none_positions is not None:
            out = self
            for pos in none_positions:
                out = out.unsqueeze(pos)
            if _owner._var_has_cpu_residency_hint(self):
                out = _owner._mark_cpu_like(out, self)
            return out
    # Plain unit-step slices are metadata-only views. Resolve their Python
    # bounds once and construct the strided view directly for CPU and CUDA,
    # avoiding the generic getitem op and its executor launch. ACL keeps the
    # native getitem path because its strided-view index helpers can be fused
    # into an unregistered ``index/void`` ACL variant during Qwen training.
    if (type(slices) is tuple and 0 < len(slices) <= self.ndim
            and type(self) is _owner._DENSE_TYPE
            and not _active_threads and not any_torch_dispatch_mode_on_stack()
            and self.placement_backend != 2
            and all(type(item) is slice for item in slices)
            and all(item.step in (None, 1) for item in slices)
            and all(item.start is None or type(item.start) is int for item in slices)
            and all(item.stop is None or type(item.stop) is int for item in slices)):
        full = slices + (slice(None),) * (self.ndim - len(slices))
        sizes = tuple(int(size) for size in self.shape)
        strides = tuple(int(stride) for stride in self.stride())
        shape = []
        offset = int(self.storage_offset())
        for axis, item in enumerate(full):
            start, stop, step = item.indices(sizes[axis])
            if step != 1:
                break
            shape.append(max(0, stop - start))
            offset += start * strides[axis]
        else:
            return _as_strided(self, tuple(shape), strides, offset)

    # A finished contiguous CPU vector is already resident in host memory.
    # Build a zero-dimensional storage view directly for integer indexing so a
    # following ``.item()`` does not launch a getitem graph node. This keeps
    # the normal native path for device, non-contiguous, and subclass cases.
    if (type(slices) is int and type(self) is _owner._DENSE_TYPE
            and not _active_threads and not any_torch_dispatch_mode_on_stack()
            and self.ndim == 1 and self.placement_backend == 0
            and self.is_finished and self._storage_is_contiguous()
            and not getattr(self, "_is_meta", False)):
        index = slices
        size = int(self.shape[0])
        if index < 0:
            index += size
        if index < 0 or index >= size:
            raise IndexError(f"index {slices} is out of bounds for dimension 0 with size {size}")
        return _as_strided(self, (), (), int(self.storage_offset()) + index)
    if plain_select and _active_threads:
        from ...wrapper_subclass import dispatch_torch_dispatch
        index = slices[-1]
        if not -(1 << 63) <= index < (1 << 63):
            raise ValueError("Overflow when unpacking long long")
        size = self.shape[dim_idx]
        if not -size <= index < size:
            raise IndexError(f"index {index} is out of bounds for dimension {dim_idx} with size {size}")
        aten = _owner.compatibility_owner(_owner.jt).ops.aten
        handled, result = dispatch_torch_dispatch(aten.select.int, (self, dim_idx, index))
        if handled:
            return result
    fast_getitem = _owner.jt.core._fast_getitem
    if plain_select or not (type(slices) is tuple and _has_custom_index(slices)):
        try:
            fast = fast_getitem(self, slices)
        except _owner.jt.JittorIndexError as exc:
            raise _index_error(exc) from None
        if fast is not NotImplemented:
            return fast
    if plain_select:
        return _native_index_with_view(self, slices, basic=True)
    if (self.ndim == 2 and self.placement_backend == 1
            and _owner.jt.flags.no_grad and not _owner.jt.flags.amp_reg):
        fast = _try_fast_advanced_getitem_cuda(self, slices)
        if fast is not None:
            return fast
    original = slices
    slices = _normalize_index_sequence(slices)
    # Convert advanced masks and scalar basic indices before native dispatch.
    slices = _normalize_getitem_index(self, slices, scalar_views=True)
    slices = _drop_trailing_full_slices(self, slices)
    slices = _align_advanced_index(self, slices)
    _validate_tuple_advanced_index_shapes(self, slices)
    if (isinstance(slices, _NativeVar) and slices.ndim == 0
            and _jittor_dtype_name(slices.dtype) == "bool"):
        # A scalar boolean index adds a leading selection axis in Torch.
        # Convert it to zero or one integer row indices without reading the
        # mask back to the host, retaining autograd and the input device.
        context = get_install_context(_owner.jt)
        native_getitem = context.state["tensor_native_api"]["_orig_getitem"]
        indices = _nonzero(slices, as_tuple=True)[0]
        out = native_getitem(self.unsqueeze(0), indices)
        if isinstance(out, _NativeVar) and _owner._var_has_cpu_residency_hint(self):
            out = _owner._mark_cpu_like(out, self)
        return out
    if (isinstance(slices, tuple)
            and any(isinstance(item, _NativeVar) and item.ndim == 0
                    and _jittor_dtype_name(item.dtype) in ("bool", "uint8")
                    for item in slices)):
        # In PyTorch, a 0-D bool/uint8 tensor inside a tuple index consumes 0 dims
        # of `self` and inserts a selection axis of size 1 (True) or 0 (False)
        # at its position. Expand `self` with a size-1 axis at each 0-D mask
        # position and replace the scalar mask with its 1-D nonzero index.
        expanded = self
        new_slices = []
        axis = 0
        # Count explicit non-None, non-0D-bool, non-Ellipsis dim consumers for Ellipsis expansion
        def _is_0d_bool(obj):
            return (isinstance(obj, _NativeVar) and obj.ndim == 0
                    and _jittor_dtype_name(obj.dtype) in ("bool", "uint8"))
        non_ellipsis_consumed = 0
        for item in slices:
            if item is None or item is Ellipsis or _is_0d_bool(item):
                continue
            if isinstance(item, _NativeVar) and _jittor_dtype_name(item.dtype) in ("bool", "uint8"):
                non_ellipsis_consumed += item.ndim
            else:
                non_ellipsis_consumed += 1
        ellipsis_dims = max(0, self.ndim - non_ellipsis_consumed)
        for item in slices:
            if _is_0d_bool(item):
                expanded = expanded.unsqueeze(axis)
                new_slices.append(_nonzero(item, as_tuple=True)[0])
                axis += 1
            elif item is Ellipsis:
                new_slices.extend([slice(None)] * ellipsis_dims)
                axis += ellipsis_dims
            elif item is None:
                new_slices.append(None)
            elif isinstance(item, _NativeVar) and _jittor_dtype_name(item.dtype) in ("bool", "uint8"):
                new_slices.append(item)
                axis += item.ndim
            else:
                new_slices.append(item)
                axis += 1
        context = get_install_context(_owner.jt)
        native_getitem = context.state["tensor_native_api"]["_orig_getitem"]
        out = native_getitem(expanded, tuple(new_slices))
        if isinstance(out, _NativeVar) and _owner._var_has_cpu_residency_hint(self):
            out = _owner._mark_cpu_like(out, self)
        return out
    # A legacy indexing sequence can normalize to a basic tuple. ACL tensor
    # indices must stay on the native reindex path. The generic fused fast
    # getter emits an ``index/void`` fused variant for patterns such as
    # ``hidden_states[:, slice_indices, :]``, which has no ACL registration.
    acl_tensor_index = (
        self.placement_backend == 2
        and isinstance(slices, tuple)
        and any(isinstance(item, _NativeVar)
                and getattr(item, "placement_backend", 0) == 2
                and _jittor_dtype_name(item.dtype) not in ("bool", "uint8")
                for item in slices)
    )
    if slices is not original and not acl_tensor_index:
        try:
            fast = fast_getitem(self, slices)
        except _owner.jt.JittorIndexError as exc:
            raise _index_error(exc) from None
        if fast is not NotImplemented:
            return fast
    return _native_index_with_view(self, slices)


def _native_index_with_view(self, slices, basic=False):
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _orig_getitem = _native['_orig_getitem']
    try:
        out = _orig_getitem(self, slices)
    except _owner.jt.JittorIndexError as exc:
        raise _index_error(exc) from None
    if isinstance(out, _NativeVar) and _owner._var_has_cpu_residency_hint(self):
        out = _owner._mark_cpu_like(out, self)
    # The core owns basic-index views and flattens them to their root.
    # Complete that record for Torch-only slice spellings; advanced
    # indexing stays a copy. No Python parent chain is needed.
    if isinstance(out, _NativeVar) and (basic or _is_basic_index(slices)):
        if not out._is_view():
            out._set_view_of(self, slices)
        try:
            data_owner = getattr(self, "_torch_data_owner", None)
            if isinstance(data_owner, _NativeVar):
                out._torch_data_owner = data_owner
                out._torch_data_path = getattr(
                    self, "_torch_data_path", ()
                ) + (slices,)
        except _owner.EXPECTED as exc:
            _owner.swallowed("torch/installers/tensor.py _torch_getitem: out._torch_data_owner = data_owner", exc)
    return out


_PREFLIGHT_ACTIVE_CACHE = False
_FAST_DATA_VIEW_CLS = None
_FAST_DATA_OWNER_PROP = None
_FAST_DATA_0D_PROP = None


def _data_get(self):
    # Only when this interpreter is actually serving the torch
    # namespace. Composition runs either way, and a plain
    # ``import jittor`` must keep Jittor's own contract, where ``.data``
    # is a numpy view -- code like ``a.data[mask]`` with a numpy mask
    # depends on it, and 2.0 is meant to leave the native interface
    # as it was.
    global _PREFLIGHT_ACTIVE_CACHE
    if not _PREFLIGHT_ACTIVE_CACHE:
        preflight = getattr(_owner.jt, "_compat_preflight_result", None)
        if getattr(preflight, "active", False):
            _PREFLIGHT_ACTIVE_CACHE = True
        else:
            _context = get_install_context(_owner.jt)
            Var = _context.state["Var"]
            _native = _context.state["tensor_native_api"]
            _native_data_descriptor = _native['_native_data_descriptor']
            from ...tensor_state import compatibility_owner
            torch_mode = (
                bool(vars(compatibility_owner(_owner.jt)).get(
                    "_torch_compat_install_complete", False))
                or compatibility_owner(_owner.jt) is not _owner.jt
            )
            if _native_data_descriptor is not None and not torch_mode:
                return _native_data_descriptor.__get__(self, Var)
    view = self._storage_data_alias()
    sd = self.__dict__
    if sd:
        st = sd.get("_torch_object_state")
        if isinstance(st, _TensorObjectState):
            is_0d = st.scalar_marker
        else:
            is_0d = bool(sd.get("_torch_0d", False))
    else:
        is_0d = False
    global _FAST_DATA_VIEW_CLS, _FAST_DATA_OWNER_PROP, _FAST_DATA_0D_PROP
    vcls = type(view)
    if _FAST_DATA_VIEW_CLS is None:
        own_p = vcls.__dict__.get("_torch_data_owner")
        z_p = vcls.__dict__.get("_torch_0d")
        if (isinstance(own_p, property) and own_p.fset is not None
                and own_p.fset.__module__ == "jittor.compat.torch.tensor_object_state"
                and isinstance(z_p, property) and z_p.fset is not None
                and z_p.fset.__module__ == "jittor.compat.torch.tensor_object_state"):
            _FAST_DATA_VIEW_CLS = vcls
            _FAST_DATA_OWNER_PROP = own_p
            _FAST_DATA_0D_PROP = z_p
    vd = view.__dict__
    if (vcls is _FAST_DATA_VIEW_CLS and not vd
            and vcls.__dict__.get("_torch_data_owner") is _FAST_DATA_OWNER_PROP
            and vcls.__dict__.get("_torch_0d") is _FAST_DATA_0D_PROP):
        vst = _TensorObjectState()
        vst.data_owner = self
        if is_0d:
            vst.scalar_marker = True
        vd["_torch_object_state"] = vst
    else:
        if is_0d:
            view._torch_0d = True
        view._torch_data_owner = self
    # Scalar-state and owner callbacks run first, as on the generic path.
    # Only the subsequent shared-memory metadata scan may be elided.
    if _PLAIN_DATA_METADATA is not None and _PLAIN_DATA_METADATA(self):
        return view
    # A fresh .data alias must retain the shared-memory descriptor so its
    # multiprocessing reduction reopens the same allocation in the child.
    for name in ("_torch_shared_memory_handle", "_torch_shared_memory_spec"):
        marker = getattr(self, name, None)
        if marker is not None:
            setattr(view, name, marker)
    from ...frontend import shared_memory_owner
    shared = shared_memory_owner(self)
    if shared is not None and shared is not self:
        view._torch_shared_memory_view_owner = shared
    return view


def _data_delete(self):
    raise RuntimeError("Deleting tensor data is not allowed. Delete tensor instead!")


_DATA_REQUIRES_GRAD_DTYPES = frozenset((
    "float16", "bfloat16", "float32", "float64", "complex64", "complex128",
))


def _data_set(self, value):
    if not isinstance(value, _NativeVar):
        raise TypeError(f"Variable data has to be a tensor, but got {_argument_type_name(value)}")
    if _jittor_dtype_name(value.dtype) not in _DATA_REQUIRES_GRAD_DTYPES and bool(self.requires_grad):
        raise RuntimeError(
            "data set to a tensor that requires gradients must be floating point or complex dtype"
        )
    # A storage swap inside a module call is a Python side effect: replaying
    # the captured device graph would skip the swap on later calls.
    _owner.jt.graph_replay_barrier("Tensor.data replaces storage during a module call")
    # torch's `x.data = y` *replaces* x's data, shape and dtype; it does not
    # copy elements into x's existing buffer. `assign` is the in-place
    # primitive used by `x.foo_()`: it writes x's values into y's storage and
    # only then aliases the two, so it demands equal element counts and would
    # clobber y. `_update` is the pure rebind. vLLM-Omni's layerwise offload
    # depends on the replace semantics -- it swaps a parameter for a
    # zero-element placeholder -- and `assign` rejected that with
    # "reshape shape is invalid for input of size [x_items(0) == y_items(1152)]".
    # Native storage replacement preserves the Var, producer and gradient
    # policy; .data neither activates an accumulator nor writes old views.
    self._update(value, logical_write=False)
    self._torch_0d = getattr(value, "_torch_0d", False)


























def _to_channels_last(source, result, copy, fmt):
    if result is source and not copy and suggests_channels_last(result, fmt):
        return result
    with _new_scope(result, None):
        return copy_channels_last_3d(result) if fmt is CHANNELS_LAST_3D else copy_channels_last(result)


_FAST_REAL_DTYPES = frozenset((
    "float32", "float16", "bfloat16", "float64",
    "int64", "int32", "int16", "int8", "uint8", "bool",
))


def _invalid_tensor_to(args, kwargs):
    def typename(value):
        if isinstance(value, (_owner.dtype, _owner.device, _owner.memory_format)):
            return "torch." + type(value).__name__
        return type(value).__name__

    parts = [typename(arg) for arg in args]
    parts.extend(f"{key}={typename(kwargs[key])}" for key in reversed(kwargs))
    got = ", ".join(parts) + (", " if not args else "")
    tail = ("bool non_blocking = False, bool copy = False, *, "
            "torch.memory_format memory_format = None)\n")
    return TypeError(
        f"to() received an invalid combination of arguments - got ({got}), but expected one of:\n"
        f" * (torch.device device = None, torch.dtype dtype = None, {tail}"
        f" * (torch.dtype dtype, {tail}"
        f" * (Tensor tensor, {tail}"
    )


def _parse_tensor_to(args, kwargs):
    """Bind Tensor.to's other, dtype and device/dtype overloads before dispatch."""
    if "other" in kwargs:
        raise _invalid_tensor_to(args, kwargs)
    options = dict(kwargs)
    if args:
        first = args[0]
        if isinstance(first, _NativeVar):
            fields = ("tensor", "non_blocking", "copy")
        elif (isinstance(first, _owner.dtype)
              or (type(first) is type and first in _PYTHON_SCALAR_DTYPES)
              or (isinstance(first, str) and first.replace("torch.", "") in _owner.dtype._registry)):
            fields = ("dtype", "non_blocking", "copy")
        else:
            fields = ("device", "dtype", "non_blocking", "copy")
        if len(args) > len(fields) or (fields[0] == "dtype" and "device" in kwargs):
            raise _invalid_tensor_to(args, kwargs)
        for name, value in zip(fields, args):
            if name in options:
                raise _invalid_tensor_to(args, kwargs)
            options[name] = value

    if "tensor" in options:
        other = options.pop("tensor")
        if not isinstance(other, _NativeVar) or "device" in options or "dtype" in options:
            raise _invalid_tensor_to(args, kwargs)
        dev, dt = other.device, other.dtype
    else:
        dev, dt = options.pop("device", None), options.pop("dtype", None)
    non_blocking = options.pop("non_blocking", False)
    copy = options.pop("copy", False)
    fmt = options.pop("memory_format", None)
    if options or not isinstance(non_blocking, bool) or not isinstance(copy, bool):
        raise _invalid_tensor_to(args, kwargs)
    if dt is not None and not isinstance(dt, _owner.dtype):
        if type(dt) is type and dt in _PYTHON_SCALAR_DTYPES:
            dt = _PYTHON_SCALAR_DTYPES[dt]
        if isinstance(dt, str):
            dt = _owner.dtype._registry.get(dt.replace("torch.", ""))
        if not isinstance(dt, _owner.dtype):
            raise _invalid_tensor_to(args, kwargs)
    if dev is not None:
        if _owner._is_index(dev):
            dev = _owner.device(dev)
        else:
            if not isinstance(dev, (str, _owner.device)) and not isinstance(getattr(dev, "type", None), str):
                raise _invalid_tensor_to(args, kwargs)
            dev = _normalize_device_arg(dev, "torch.Tensor.to")
            if not isinstance(dev, _owner.device):
                dev = (_owner.device(dev) if isinstance(dev, str)
                       else _owner.device(dev.type, getattr(dev, "index", None)))
        if dev.type in ("cuda", "npu") and dev.index is None:
            dev = _owner.device(dev.type, max(int(_owner.jt.core.current_device()), 0))
    return dev, dt, non_blocking, copy, fmt


def _dispatch_to_copy(self, parsed):
    from ...wrapper_subclass import dispatch_public_op
    dev, dt, non_blocking, copy, fmt = parsed
    if (not copy and (dt is None or dt == self.dtype)
            and (dev is None or dev == self.device)):
        if (fmt in (None, PRESERVE_FORMAT)
                or (fmt is CONTIGUOUS_FORMAT and _api_is_contiguous(self))
                or (fmt in (CHANNELS_LAST, CHANNELS_LAST_3D)
                    and suggests_channels_last(self, fmt))):
            return False, None
    # Without a dtype, to() forwards the complete source TensorOptions.
    if dt is None:
        options = {"dtype": self.dtype, "layout": self.layout,
                   "device": self.device if dev is None else dev}
    else:
        options = {"dtype": dt}
        if dev is not None:
            options["device"] = dev
    if non_blocking:
        options["non_blocking"] = True
    if fmt is not None:
        options["memory_format"] = coerce_memory_format(fmt)
    return dispatch_public_op("_to_copy", (self,), options)


def _to(self, *args, **kwargs):
    parsed = None
    if _active_threads or (type(self) is not _owner._DENSE_TYPE
                           and getattr(type(self), "__torch_dispatch__", None) is not None):
        parsed = _parse_tensor_to(args, kwargs)
        handled, result = _dispatch_to_copy(self, parsed)
        if handled:
            return result
    d = getattr(self, "__dict__", None)
    is_meta = getattr(self, "_is_meta", False)
    plain_dict = not d
    if not plain_dict and len(d) == 1:
        st = d.get("_torch_object_state")
        if (type(st) is _TensorObjectState
                and not st.force_cpu
                and not st.scalar_marker
                and st.rms_norm_unit_weight is None):
            plain_dict = True
    if plain_dict and not is_meta:
        if len(args) == 1 and not kwargs:
            arg0 = args[0]
            if isinstance(arg0, _owner.dtype):
                tgt_name = arg0.name
                src_name = _jittor_dtype_name(self.dtype)
                placement = self.placement_backend
                if src_name == tgt_name:
                    if placement == 0 or (placement > 0 and self.location() != "cpu"):
                        return self
                elif (tgt_name in _FAST_REAL_DTYPES and src_name in _FAST_REAL_DTYPES
                      and (not d or tgt_name != "float32" or src_name not in ("float16", "bfloat16"))
                      and placement > 0 and self.location() != "cpu"):
                    res = self.cast(tgt_name)
                    if (tgt_name == "float64" and placement == 1
                            and not _owner.jt.compiler.has_rocm
                            and src_name in ("float32", "float16", "bfloat16")
                            and (_owner.jt.flags.no_grad or not self.requires_grad)
                            and self._storage_is_contiguous()
                            and not res.is_finished and not res._mem_ptr_now):
                        res.__dict__["_jt_widen_f64_src"] = (
                            self,
                            self._saved_storage_version(),
                            res.var_ptr,
                            res._saved_storage_version(),
                            res._producer_name(),
                        )
                    return res
            elif type(arg0) is str:
                placement = self.placement_backend
                if arg0 == "cpu" and placement == 0:
                    return self
                # Plain ACL transfers need neither dtype conversion nor
                # layout parsing. Keep the regular device-copy graph nodes.
                if placement == 2 and arg0 == "cpu":
                    return _owner._make_cpu_resident(self)
                if (placement == 0 and arg0 == "npu"
                        and _owner.jt.compiler.has_acl):
                    return _owner._make_cuda_resident(self, force=True, device=arg0)
                if placement > 0 and self.location() != "cpu":
                    if arg0 == "cuda":
                        if int(self.device_id) == max(int(_owner.jt.core.current_device()), 0):
                            return self
                    elif arg0.startswith("cuda:"):
                        idx_s = arg0[5:]
                        if idx_s.isdigit() and int(idx_s) == int(self.device_id):
                            return self
                    elif placement == 2:
                        if arg0 in ("npu", "acl"):
                            if int(self.device_id) == max(int(_owner.jt.core.current_device()), 0):
                                return self
                        elif arg0.startswith(("npu:", "acl:")):
                            idx_s = arg0[4:]
                            if idx_s.isdigit() and int(idx_s) == int(self.device_id):
                                return self
            elif isinstance(arg0, _owner.device):
                placement = self.placement_backend
                dt_kind = arg0.type
                if dt_kind == "cpu" and placement == 0:
                    return self
                if placement > 0 and self.location() != "cpu":
                    if (dt_kind == "cuda" and placement > 0) or (dt_kind in ("npu", "acl") and placement == 2):
                        tgt_idx = max(int(_owner.jt.core.current_device()), 0) if arg0.index is None else int(arg0.index)
                        if int(self.device_id) == tgt_idx:
                            return self
    elif d and d.get("_torch_wrapper_meta") is not None:
        from ...wrapper_subclass import _w_to
        return _w_to(self, *args, **kwargs)
    # A dtype-only no-op is common between model layers. Explicit placement
    # already names this tensor's device, so there is no target to resolve.
    # A device tensor parked on the host must still take the migration path.
    if (len(args) == 1 and not kwargs and isinstance(args[0], _owner.dtype)) or (
            not args and len(kwargs) == 1 and isinstance(kwargs.get("dtype"), _owner.dtype)):
        tgt_dtype = args[0] if args else kwargs["dtype"]
        tag = d.get("_jt_interleaved_rope") if d else None
        if tag is not None:
            fused = interleaved_rope.cast(self, tgt_dtype.name, tag)
            if fused is not None:
                return _owner._mark_cpu_like(fused, self)
        nhwc_norm = d.get("_jt_nhwc_norm") if d else None
        if nhwc_norm is not None:
            from jittor.backends.cuda.kernels.nn.nhwc_channel_norm_cuda import (
                try_nhwc_channel_norm_cast_cuda,
            )
            fused = try_nhwc_channel_norm_cast_cuda(self, tgt_dtype.name)
            if fused is not None:
                return _owner._mark_cpu_like(fused, self)
        src_name = _jittor_dtype_name(self.dtype)
        if src_name == tgt_dtype.name:
            placement = self.placement_backend
            if placement == 0 or (placement > 0 and self.location() != "cpu"):
                return self
        # A dtype-only cast on an accelerator tensor inherits its explicit
        # placement. Keep the ordinary cast hooks (including widening
        # provenance) for tensors carrying compatibility state, such as
        # detached data aliases.
        elif (src_name in _FAST_REAL_DTYPES and tgt_dtype.name in _FAST_REAL_DTYPES
              and self.placement_backend > 0 and self.location() != "cpu"
              and not is_meta):
            res = _cast_if_needed(self, tgt_dtype.name)
            if (tgt_dtype.name == "float64"
                    and self.placement_backend == 1
                    and not _owner.jt.compiler.has_rocm
                    and src_name in ("float32", "float16", "bfloat16")
                    and (_owner.jt.flags.no_grad or not self.requires_grad)
                    and self._storage_is_contiguous()
                    and not res.is_finished and not res._mem_ptr_now):
                res.__dict__["_jt_widen_f64_src"] = (
                    self,
                    self._saved_storage_version(),
                    res.var_ptr,
                    res._saved_storage_version(),
                    res._producer_name(),
                )
            return res
    # Same-device no-op (e.g. ``mask.to(device)``, ``x.to("cuda:0")``,
    # ``x.to(device=device)``, or ``x.to(device=device, dtype=dtype)``).
    if not is_meta:
        if len(args) == 1 and not kwargs and type(args[0]) is str:
            arg0 = args[0]
            placement = self.placement_backend
            if arg0 == "cpu" and placement == 0:
                return self
            if placement > 0 and self.location() != "cpu":
                if arg0 == "cuda":
                    if int(self.device_id) == max(int(_owner.jt.core.current_device()), 0):
                        return self
                elif arg0.startswith("cuda:"):
                    idx_s = arg0[5:]
                    if idx_s.isdigit() and int(idx_s) == int(self.device_id):
                        return self
                elif placement == 2:
                    if arg0 in ("npu", "acl"):
                        if int(self.device_id) == max(int(_owner.jt.core.current_device()), 0):
                            return self
                    elif arg0.startswith(("npu:", "acl:")):
                        idx_s = arg0[4:]
                        if idx_s.isdigit() and int(idx_s) == int(self.device_id):
                            return self
        elif len(args) == 1 and not kwargs and isinstance(args[0], _owner.device):
            tgt = args[0]
            placement = self.placement_backend
            if tgt.type == "cpu" and placement == 0:
                return self
            if ((tgt.type == "cuda" and placement > 0)
                    or (tgt.type in ("npu", "acl") and placement == 2)) and self.location() != "cpu":
                tgt_idx = tgt.index
                if tgt_idx is None:
                    tgt_idx = max(int(_owner.jt.core.current_device()), 0)
                if int(tgt_idx) == int(self.device_id):
                    return self
        elif not args and (
                (len(kwargs) == 1 and "device" in kwargs)
                or (len(kwargs) == 2 and "device" in kwargs and "dtype" in kwargs)):
            tgt = kwargs["device"]
            tgt_dt = kwargs.get("dtype")
            dt_ok = (tgt_dt is None or (
                isinstance(tgt_dt, _owner.dtype)
                and _jittor_dtype_name(self.dtype) == tgt_dt.name))
            if dt_ok:
                placement = self.placement_backend
                if isinstance(tgt, _owner.device):
                    if tgt.type == "cpu" and placement == 0:
                        return self
                    if ((tgt.type == "cuda" and placement > 0)
                            or (tgt.type in ("npu", "acl") and placement == 2)) and self.location() != "cpu":
                        tgt_idx = tgt.index
                        if tgt_idx is None:
                            tgt_idx = max(int(_owner.jt.core.current_device()), 0)
                        if int(tgt_idx) == int(self.device_id):
                            return self
                elif tgt == "cpu" and placement == 0:
                    return self
                elif ((tgt == "cuda" and placement > 0)
                        or (tgt in ("npu", "acl") and placement == 2)) and self.location() != "cpu":
                    if int(self.device_id) == max(int(_owner.jt.core.current_device()), 0):
                        return self
    # Matching another tensor need not turn its explicit placement into a
    # Python device and resolve it again. Keep copies, casts, meta tensors and
    # accelerator storage parked on the host on the ordinary conversion path.
    if len(args) == 1 and not kwargs and isinstance(args[0], _NativeVar):
        other = args[0]
        placement = self.placement_backend
        if (placement >= 0 and placement == other.placement_backend
                and self.device_id == other.device_id
                and _jittor_dtype_name(self.dtype) == _jittor_dtype_name(other.dtype)
                and not getattr(self, "_is_meta", False)
                and not getattr(other, "_is_meta", False)
                and (placement == 0 or self.location() != "cpu")):
            return self
    dev, dt, _, copy, memory_format = parsed or _parse_tensor_to(args, kwargs)
    ds = dt.name if dt is not None else None
    if dev is None:
        dev = self.device
    is_meta = getattr(self, "_is_meta", False)
    target_meta = getattr(dev, "type", str(dev).split(":", 1)[0]) == "meta"
    if memory_format not in (None, PRESERVE_FORMAT, CONTIGUOUS_FORMAT, CHANNELS_LAST, CHANNELS_LAST_3D):
        raise NotImplementedError(
            "to supports preserve_format, contiguous_format, channels_last and channels_last_3d"
        )
    if is_meta and not target_meta:
        raise NotImplementedError("Cannot copy out of meta tensor; no data!")
    if target_meta:
        from ...frontend import tensor_frontend
        from ...tensor_layout import resolve_meta_strides
        src_ds = _jittor_dtype_name(self.dtype)
        target_ds = ds or src_ds
        shape = tuple(int(d) for d in self.shape)
        src_strides = tuple(int(s) for s in self._storage_strides())
        target_strides = resolve_meta_strides(
            shape, src_strides=src_strides, memory_format=memory_format,
        )
        same_layout = (
            memory_format in (None, PRESERVE_FORMAT)
            or target_strides == src_strides
        )
        if is_meta and not copy and target_ds == src_ds and same_layout:
            return self
        owner = get_install_context(_owner.jt).target_namespace
        with tensor_frontend(owner.Var):
            out = _owner.jt.core.meta_to(self, target_ds, list(target_strides))
        if getattr(self, "_torch_0d", False):
            out._torch_0d = True
        return out
    if memory_format is CHANNELS_LAST and self.ndim != 4:
        raise RuntimeError("required rank 4 tensor to use channels_last format")
    if memory_format is CHANNELS_LAST_3D and self.ndim != 5:
        raise RuntimeError("required rank 5 tensor to use channels_last_3d format")
    channels_last = memory_format in (CHANNELS_LAST, CHANNELS_LAST_3D)
    contiguous_fmt = memory_format is CONTIGUOUS_FORMAT
    skip_clone = channels_last or (contiguous_fmt and not is_meta and not self.is_contiguous())
    out = self.clone() if copy and not skip_clone else self
    if ds is not None:
        out = _cast_if_needed(out, ds)
    # Honor memory_format=torch.contiguous_format. Materialize on GPU before any
    # CPU migration so large permute/cast transfers avoid slow strided CPU copies.
    if contiguous_fmt and not is_meta and not out.is_contiguous():
        if not (_owner._device_is_cuda(dev) and out.placement_backend == 0):
            out = out.contiguous()
    # Honor an explicit device= target by migrating residency. device=None
    # (the common .to(dtype) call) leaves placement on the global default.
    if _owner._device_is_cpu(dev):
        out = _owner._make_cpu_resident(out)
    elif _owner._device_is_cuda(dev):
        if out.placement_backend >= 0:
            out = _owner._make_cuda_resident(out, force=True, device=dev)
            if contiguous_fmt and not is_meta and not out.is_contiguous():
                out = out.contiguous()
            return _to_channels_last(self, out, copy, memory_format) if channels_last else out
        out = _owner._make_cuda_resident(out, force=True, device=dev)
        if contiguous_fmt and not is_meta and not out.is_contiguous():
            out = out.contiguous()
        if out is not self and getattr(self, "_torch_0d", False):
            out._torch_0d = True
    if getattr(self, "_torch_0d", False):
        out._torch_0d = True
    return _to_channels_last(self, out, copy, memory_format) if channels_last else out



def _type_as(self, other):
    """Match ``Tensor.type_as`` by inheriting dtype and device from ``other``."""
    if not isinstance(other, _NativeVar):
        raise TypeError("type_as expects a Tensor argument")
    # Passing the tensor itself through ``_to`` applies both its dtype and
    # device. Jittor's native ``type_as`` only changes dtype, which leaves
    # CUDA constants created by Transformers on the host.
    return _to(self, other)

from ...frontend import shared_memory_owner as _shared_memory_owner


_DETACH_CACHE_JT = None
_DETACH_CACHE_NATIVE = None
_DETACH_CACHE_STOP_ALWAYS = False


def _var_detach(self):
    sd = self.__dict__
    if sd and sd.get("_torch_wrapper_meta") is not None:
        from ...wrapper_subclass import _w_detach
        return _w_detach(self)
    global _DETACH_CACHE_JT, _DETACH_CACHE_NATIVE, _DETACH_CACHE_STOP_ALWAYS
    jt_mod = _owner.jt
    if jt_mod is _DETACH_CACHE_JT:
        _native_detach = _DETACH_CACHE_NATIVE
        stop_always = _DETACH_CACHE_STOP_ALWAYS
    else:
        state = get_install_context(jt_mod).state
        _native_detach = state["tensor_native_api"]["_native_detach"]
        stop_always = state["Var"] is not _NativeVar
        _DETACH_CACHE_JT = jt_mod
        _DETACH_CACHE_NATIVE = _native_detach
        _DETACH_CACHE_STOP_ALWAYS = stop_always
    out = _native_detach(self)
    # Jittor's native detach marks the producing clone op as stopped while
    # leaving the returned Var's requires_grad bit set.  Torch's detached
    # tensor is a stopped leaf.  The torch-facing runtime selects
    # EXPLICIT_REQUIRES_GRAD, so apply that policy at this API boundary;
    # native Jittor callers retain the native behavior.
    if stop_always:
        out = out.stop_grad()
    else:
        policy = getattr(getattr(jt_mod, "autograd", None), "get_policy", None)
        if policy is not None and policy().stop_outputs_when_inputs_stopped:
            out = out.stop_grad()
    if sd:
        if sd.get("_torch_0d", False):
            out._torch_0d = True
        widen = sd.get("_jt_widen_f64_src")
        if widen is not None and len(widen) == 5:
            orig_w, orig_ver_w, exp_ptr_w, exp_ver_w, exp_prod_w = widen
            if (not self.is_finished and not self._mem_ptr_now
                    and not out.is_finished and not out._mem_ptr_now
                    and self.var_ptr == exp_ptr_w
                    and self._saved_storage_version() == exp_ver_w
                    and self._producer_name() == exp_prod_w):
                out.__dict__["_jt_widen_f64_src"] = (
                    orig_w,
                    orig_ver_w,
                    out.var_ptr,
                    out._saved_storage_version(),
                    out._producer_name(),
                )
        if "_torch_shared_memory_handle" in sd or "_torch_shared_memory_view_owner" in sd:
            shared = _shared_memory_owner(self)
            if shared is self:
                out._torch_shared_memory_handle = sd["_torch_shared_memory_handle"]
                out._torch_shared_memory_spec = sd["_torch_shared_memory_spec"]
            elif shared is not None:
                out._torch_shared_memory_view_owner = shared
    return out


def _var_detach_inplace(self):
    if self._has_view_provenance():
        raise RuntimeError("Can't detach views in-place. Use detach() instead.")
    if self.is_backward_leaf:
        # Keep earlier graph edges to this leaf usable after requires_grad_()
        # is restored. A permanent stop_grad would sever those old edges.
        context = get_install_context(_owner.jt)
        context.state["tensor_native_api"]["_native_requires_grad"].__set__(self, False)
    else:
        # Rebind the holder to the native storage-sharing detached alias so
        # consumers built before this call retain the original producer.
        self.assign(_var_detach(self))
        self.stop_grad()
    return self


_NUMPY_EXPORT_DTYPES = {
    "bool": "bool",
    "uint8": "uint8",
    "int8": "int8",
    "uint16": "uint16",
    "int16": "int16",
    "uint32": "uint32",
    "int32": "int32",
    "uint64": "uint64",
    "int64": "int64",
    "float16": "float16",
    "float32": "float32",
    "float64": "float64",
    "complex64": "complex64",
    "complex128": "complex128",
}


def _var_numpy(self, *, force=False):
    if _INTERNAL_NUMPY_EXPORT_DEPTH[0] > 0:
        return _internal_host_numpy(self)
    import ctypes as _ctypes
    np = _owner.np
    dt_name = _jittor_dtype_name(self.dtype)
    if getattr(self, "_is_meta", False):
        if force:
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")
        raise TypeError(
            "can't convert meta device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first."
        )
    if not force:
        if _is_cuda(self):
            raise TypeError(
                f"can't convert {self.device} device type tensor to numpy. "
                "Use Tensor.cpu() to copy the tensor to host memory first."
            )
        if (bool(getattr(self, "requires_grad", False))
                and not bool(getattr(_owner.jt.flags, "no_grad", False))):
            raise RuntimeError(
                "Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead."
            )
    if dt_name not in _NUMPY_EXPORT_DTYPES:
        pretty = "BFloat16" if dt_name == "bfloat16" else dt_name
        raise TypeError(f"Got unsupported ScalarType {pretty}")
    np_dt = np.dtype(_NUMPY_EXPORT_DTYPES[dt_name])
    src = self.detach() if force else self
    if force and _is_cuda(src):
        src = src.cpu()
        return _internal_host_numpy(src).astype(np_dt, copy=False)
    # Materialize host memory and build a zero-copy strided ndarray view.
    src.sync()
    is_0d = src.ndim == 0 or (getattr(self, "_torch_0d", False) and int(src.numel()) == 1 and len(src.shape) <= 1)
    shape = () if is_0d else tuple(int(s) for s in src.shape)
    if int(src.numel()) == 0:
        return np.empty(shape, dtype=np_dt)
    ptr = int(src._storage_address)
    if ptr == 0:
        return np.empty(shape, dtype=np_dt)
    itemsize = int(np_dt.itemsize)
    if is_0d:
        byte_strides = ()
        max_byte = itemsize
    else:
        elem_strides = tuple(int(st) for st in src.stride())
        byte_strides = tuple(st * itemsize for st in elem_strides)
        max_elem = sum((d - 1) * max(0, st) for d, st in zip(shape, elem_strides) if d > 1)
        max_byte = (max_elem + 1) * itemsize
    raw_buf = (_ctypes.c_char * max(1, max_byte)).from_address(ptr)
    raw_buf._keepalive_tensor = src
    return np.ndarray(shape=shape, dtype=np_dt, buffer=raw_buf, offset=0, strides=byte_strides)


def _var_item(self):
    """Read one scalar while keeping the tensor and its aliases on their device."""
    if _owner.jt.flags.keep_graph == 2 and self.numel() == 1:
        from jittor._runtime.step_capture import guarded_predicate, guarded_scalar

        scalar = (guarded_predicate(self) if _jittor_dtype_name(self.dtype) == "bool"
                  else guarded_scalar(self))
        if scalar is not None:
            return scalar
    if _JT_HOST_TAGS and id(self) in _JT_HOST_TAGS:
        # Reading the cached parent for item() is an internal scalar transfer.
        # Keep the public numpy() checks on CUDA and trainable tensors intact.
        with _internal_numpy_export_scope():
            ok, val = _read_host_scalar(self, allow_sync=True)
        if ok:
            return val
    return self._item_without_migration()


def _var_cpu(self, *a, **k):
    if self._is_meta:
        raise NotImplementedError("Cannot copy out of meta tensor; no data!")
    out = _owner._make_cpu_resident(self)
    if out.placement_backend >= 0:
        return out
    try:
        out._jittor_torch_force_cpu = True
        if getattr(self, "_torch_0d", False):
            out._torch_0d = True
    except (AttributeError, TypeError) as exc:
        _owner.swallowed("torch/installers/tensor.py _var_cpu: out._jittor_torch_force_cpu = True", exc)
    return out


def _var_cuda(self, device=None, *a, **k):
    if self._is_meta:
        raise NotImplementedError("Cannot copy out of meta tensor; no data!")
    # `.cuda()` with no argument is `.to("cuda")`, and a bare "cuda" is the
    # *current* device in torch. Passing `device=None` down instead made the
    # placed branch below read the Var's own device and keep it there, so
    # `x_on_cuda1.cuda()` with current_device()==0 stayed on cuda:1 while
    # `x_on_cuda1.to("cuda")` -- the same request, one line apart -- moved to
    # cuda:0. See types.current_accelerator_index.
    if device is None:
        device = "cuda"
    if self.placement_backend >= 0:
        return _owner._make_cuda_resident(self, force=True, device=device)
    _owner._set_use_cuda()
    out = _owner._make_cuda_resident(self, force=True)
    # .cuda(N) is .to("cuda:N"); a bare .cuda() is the current device.
    out = _owner._move_to_cuda_index(
        out, device, _owner.current_accelerator_index())
    if getattr(self, "_torch_0d", False):
        out._torch_0d = True
    return out


def _cast_if_needed(tensor, dtype):
    if _jittor_dtype_name(tensor.dtype) == dtype:
        return tensor
    if dtype in ("float16", "bfloat16") and _owner.jt.flags.no_grad:
        offer = getattr(tensor, "_jt_modulated_ln_cast", None)
        if offer is not None and not tensor.is_finished:
            out_stamp, operands, stamps, eps, one_plus = offer
            if (dtype == _jittor_dtype_name(operands[0].dtype)
                    and _modulated_ln_stamp(tensor) == out_stamp
                    and tuple(map(_modulated_ln_stamp, operands)) == stamps):
                from jittor._runtime.dispatch import try_dispatch

                narrowed = try_dispatch("nn.layer_norm.modulated.mixed", *operands, eps,
                                        one_plus=one_plus, output_dtype=dtype,
                                        ignore_consumer=tensor)
                if narrowed is not None:
                    return narrowed
    if dtype in ("float16", "bfloat16") and _owner.jt.flags.no_grad:
        offer = getattr(tensor, "_jt_narrow_layer_norm", None)
        if offer is not None and not tensor.is_finished and tensor._saved_storage_version() == offer[0]:
            result = offer[1](dtype)
            if result is not None:
                return result
    out = tensor.cast(dtype)
    if (dtype == "float32" and _owner.jt.flags.no_grad
            and _jittor_dtype_name(tensor.dtype) in ("float16", "bfloat16")):
        out._jt_widen_src = (tensor, _modulated_ln_stamp(tensor))
    return out


def _var_type(self, dst_type=None, non_blocking=False, **kw):
    if dst_type is None:
        base = _DTYPE_TO_TYPENAME.get(_jittor_dtype_name(self.dtype), "torch.FloatTensor")
        return base.replace("torch.", "torch.cuda.", 1) if bool(getattr(self, "is_cuda", False)) else base
    target = self
    if isinstance(dst_type, str) and dst_type in _TYPENAME_TO_DTYPE:
        if dst_type.startswith("torch.cuda."):
            if not bool(getattr(target, "is_cuda", False)):
                target = target.cuda()
        elif bool(getattr(target, "is_cuda", False)):
            target = target.cpu()
        return _cast_if_needed(target, _TYPENAME_TO_DTYPE[dst_type])
    # Typed tensor classes (torch.BoolTensor, torch.cuda.DoubleTensor, ...) carry
    # `_jdtype` or `_tensor_name` + `__module__`; they migrate CPU <-> CUDA.
    typed_dtype = getattr(dst_type, "_jdtype", None)
    tensor_name = getattr(dst_type, "_tensor_name", None)
    if typed_dtype is None and tensor_name is not None:
        mod = getattr(dst_type, "__module__", "")
        full_name = f"{mod}.{tensor_name}" if mod else f"torch.{tensor_name}"
        typed_dtype = _TYPENAME_TO_DTYPE.get(full_name)
    if typed_dtype is not None:
        if getattr(dst_type, "__module__", "").startswith("torch.cuda"):
            if not bool(getattr(target, "is_cuda", False)):
                target = target.cuda()
        elif bool(getattr(target, "is_cuda", False)):
            target = target.cpu()
        return _cast_if_needed(target, typed_dtype)
    ds = _owner._dtype_to_str(dst_type)
    return _cast_if_needed(target, ds) if ds is not None else target


def _complex_scalar_var(value, like=None):
    # Python/NumPy complex scalars are not accepted by Jittor's automatic
    # Var converter, so materialize one; the arithmetic remains a normal
    # device op. It must be 0-dim: a one-element vector broadcast
    # `1j * tensor(0.3)` to shape [1] and joined promotion as a dimensioned
    # tensor. Torch treats the Python number as a weak scalar computed in the
    # tensor's precision: double for float64/complex128 operands, otherwise
    # the default complex64. Building the scalar in that dtype keeps its value
    # exact (0.1j in complex64 would round 0.1 to float32 under a complex128
    # result) while the 0-dim tier yields Torch's result dtype.
    dtype = _owner.np.complex64
    if like is not None and _jittor_dtype_name(like.dtype) in ("float64", "complex128"):
        dtype = _owner.np.complex128
    data = _owner.np.asarray(value, dtype=dtype)
    if like is None:
        return _owner.jt.array(data).stop_grad()
    from jittor._core.var import device_scope_like
    with device_scope_like(like, prefer_reference=True):
        return _owner.jt.array(data).stop_grad()


def _ndarray_operand_var(value, like):
    """A NumPy array operand as a constant Var beside ``like``, in its own dtype.

    torch converts it to a tensor that does not require grad; the native
    converter made a Var that does (every float Var requires grad by
    default), so ``np_array / t`` reported requires_grad=True for constant
    inputs and NumPy then refused to convert the result.
    """
    arr = _owner.np.ascontiguousarray(value)
    if bool(getattr(like, "is_cuda", False)):
        var = _owner.jt.array(arr, dtype=str(value.dtype)).stop_grad()
        var = _move_to_accel_like(var, like)
    else:
        _prev = _owner.jt.core._set_construction_placement(0, 0)
        try:
            var = _owner.jt.array(arr, dtype=str(value.dtype)).stop_grad()
        finally:
            _owner.jt.core._restore_construction_placement(_prev)
        if getattr(var, "placement_backend", 0) != 0:
            var = var.cpu()
    return var


def _truediv_target(da, db):
    _context = get_install_context(_owner.jt)
    g = _context.target_namespace
    r = _promote_pair(da, db)
    if r.startswith(("float", "bfloat", "complex")):
        return r
    return _owner._dtype_to_str(g.get_default_dtype()) or "float32"


def _scalar_dtype_name(x):
    _context = get_install_context(_owner.jt)
    g = _context.target_namespace
    if isinstance(x, bool):
        return "bool"
    if isinstance(x, int):
        return "int64"
    if isinstance(x, float):
        return _owner._dtype_to_str(g.get_default_dtype()) or "float32"
    if isinstance(x, complex):
        return "complex64"
    return None


def _is_cuda(self):
    if getattr(self, "_is_meta", False):
        return False
    if self.placement_backend >= 0:
        return self.placement_backend != 0
    if not (_owner.jt.flags.use_cuda or getattr(_owner.jt.compiler, "has_acl", 0)):
        return False
    return not _owner._var_is_cpu_resident(self)


def _narrow_int_arg(value, name, *, allow_scalar_tensor=False):
    import operator as _operator
    if isinstance(value, (bool, _owner.np.bool_)):
        raise TypeError(f"narrow(): {name} must be an int, not bool")
    if isinstance(value, _NativeVar):
        if not allow_scalar_tensor:
            raise TypeError(f"narrow(): {name} must be an int, not Tensor")
        if value.ndim != 0:
            raise RuntimeError("start must be an 0-dim integral Tensor.")
        sdt = _jittor_dtype_name(value.dtype)
        if sdt not in _VALID_INDEX_VAR_DTYPES or sdt == "bool":
            raise RuntimeError("start must be an 0-dim integral Tensor.")
        return int(value.item())
    return _operator.index(value)


def _narrow(self, dim, start, length):
    nd = self.ndim
    if nd == 0:
        raise RuntimeError("narrow() cannot be applied to a 0-dim tensor.")
    dim_i = _narrow_int_arg(dim, "dim")
    if dim_i < -nd or dim_i >= nd:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {dim_i})"
        )
    d = dim_i if dim_i >= 0 else dim_i + nd
    dim_size = int(self.shape[d])
    start_i = _narrow_int_arg(start, "start", allow_scalar_tensor=True)
    length_i = _narrow_int_arg(length, "length")
    if start_i < -dim_size or start_i > dim_size:
        raise IndexError(
            f"start out of range (expected to be in range of [{-dim_size}, {dim_size}], but got {start_i})"
        )
    if start_i < 0:
        start_i += dim_size
    if length_i < 0:
        raise RuntimeError("narrow(): length must be non-negative.")
    if start_i + length_i > dim_size:
        raise RuntimeError(
            f"start ({start_i}) + length ({length_i}) exceeds dimension size ({dim_size})."
        )
    if nd == 1 and d == 0:
        return self[slice(start_i, start_i + length_i)]
    sl = [slice(None)] * nd
    sl[d] = slice(start_i, start_i + length_i)
    return self[tuple(sl)]


def _stride(self, dim=None):
    d = getattr(self, "__dict__", None)
    if d is not None and "_jittor_torch_meta_layout" in d:
        st = d["_jittor_torch_meta_layout"][0]
        return tuple(st) if dim is None else st[dim]
    st = self._storage_strides()
    if dim is None:
        return tuple(st)
    return st[dim]


#: CPU-only fallback marker set when CUDA is unavailable; under CUDA,
#: ``is_pinned()`` queries the physical pinned host allocator directly.
_PINNED_ATTRIBUTE = "_jittor_torch_pinned"


def _is_pinned(self, device=None):
    """torch.Tensor.is_pinned -- is this tensor backed by pinned host memory?

    When CUDA is enabled, inspects the underlying storage allocator directly
    (including zero-copy views/slices/detaches sharing that storage) so physical
    page-locked residency and ``is_pinned()`` always agree. On CPU-only builds
    without CUDA, falls back to ``_PINNED_ATTRIBUTE``.
    """
    if getattr(self, "_torch_wrapper_meta", None) is not None:
        from ...wrapper_subclass import _w_is_pinned
        return _w_is_pinned(self, device=device)
    if self.numel() == 0:
        return False
    if _IS_PINNED_HOST_VAR is not None and _IS_PINNED_HOST_VAR(self):
        return True
    if _owner.jt.flags.use_cuda:
        return False
    if self.placement_backend != 0:
        return False
    return bool(getattr(self, _PINNED_ATTRIBUTE, False))


class _PinHostCopy(_owner.jt.Function):
    """Differentiable copy into genuinely page-locked host storage."""

    def execute(self, src):
        tensor_type = get_install_context(_owner.jt).state["Var"]
        out = _PIN_HOST_TENSOR(src, tensor_type)
        if out is None:
            return None
        out.start_grad()
        return out

    def grad(self, grad_output):
        return grad_output


def _pin_memory(self, device=None):
    """torch.Tensor.pin_memory -- copy to page-locked host storage on CUDA.

    When CUDA is enabled, allocates page-locked host storage via the dedicated
    pinned host allocator (preserving non-broadcast strides and autograd when
    ``requires_grad`` is active) so ``non_blocking=True`` H2D transfers overlap
    asynchronously. Already-pinned tensors and their views are returned as-is.
    When CUDA is disabled, returns an independent host-resident copy (note:
    in CPU-only mode without CUDA, gradient-tracked non-dense views clone to
    contiguous storage).
    """
    if getattr(self, "_torch_wrapper_meta", None) is not None:
        from ...wrapper_subclass import _w_pin_memory
        return _w_pin_memory(self, device=device)
    if _is_cuda(self):
        # torch refuses here ("only dense CPU tensors can be pinned"), but it
        # can afford to: in torch the tensor a caller pins is already on the
        # host, while under this facade a tensor built with no `device=` is on
        # the accelerator, because that is what jittor's ambient placement
        # means. Refusing would abort ordinary staging code that runs on
        # torch. Copying it to the host is what the caller asked for and
        # nothing about the result is misreported -- but it is a difference,
        # so it goes on the record once.
        _degraded(
            "torch.Tensor.pin_memory",
            "a tensor already on an accelerator is copied to the host rather "
            "than refused, because this facade places a device-less tensor on "
            "the accelerator where torch places it on the host")
    if _is_pinned(self):
        return self
    shape = tuple(int(d) for d in self.shape)
    strides = tuple(int(st) for st in self.stride())
    if self.numel() > 0:
        for di, si in zip(shape, strides):
            if di > 1 and si <= 0:
                raise RuntimeError(
                    "unsupported operation: more than one element of the written-to "
                    "tensor refers to a single memory location. Please clone() the "
                    "tensor before performing the operation."
                )
    if (_PIN_HOST_TENSOR is not None and _owner.jt.flags.use_cuda
            and self.numel() > 0
            and getattr(self, "_torch_wrapper_meta", None) is None):
        tensor_type = get_install_context(_owner.jt).state["Var"]
        if not _owner.jt.flags.no_grad and self.requires_grad:
            pinned = _PinHostCopy.apply(self)
            if pinned is not None:
                pinned.sync(False, False)
        else:
            pinned = _PIN_HOST_TENSOR(self, tensor_type)
        if pinned is not None and pinned._mem_ptr_now:
            pinned._jittor_torch_ext_mutable = True
            if getattr(self, "_torch_0d", False):
                pinned._torch_0d = True
            return pinned
    dense = tuple(_dense_strides(shape)) if shape else ()
    has_non_dense_strides = bool(shape) and strides != dense
    if self.numel() == 0:
        out = _var_cpu(self)
        if out is self:
            out = _var_cpu(self.clone())
        if has_non_dense_strides and out.stride() != strides:
            out = out.as_strided(shape, strides, 0)
        return out
    if has_non_dense_strides and (_owner.jt.flags.no_grad or not self.requires_grad):
        span = 1 + sum((di - 1) * si for di, si in zip(shape, strides) if di > 0)
        cpu_src = _var_cpu(self)
        g = get_install_context(_owner.jt).target_namespace
        flat = g.empty((span,), dtype=self.dtype, device="cpu")
        src_flat = cpu_src.as_strided((span,), (1,), int(cpu_src.storage_offset()))
        flat.copy_(src_flat)
        out = flat.as_strided(shape, strides, 0)
        out._jittor_torch_ext_mutable = True
    else:
        out = _var_cpu(self)
        if out is self:
            out = _var_cpu(self.clone())
    # Never claim is_pinned() == True on pageable fallback storage when CUDA is active.
    if not _owner.jt.flags.use_cuda:
        try:
            setattr(out, _PINNED_ATTRIBUTE, True)
        except (AttributeError, TypeError) as exc:
            _owner.swallowed("torch/installers/tensor/method_api.py _pin_memory: "
                             "setattr(out, _PINNED_ATTRIBUTE, True)", exc,
                             "is_pinned() will report False for a tensor pin_memory() produced")
    return out


def _as_byte_view(var):
    """A contiguous uint8 view of a contiguous tensor's own bytes.

    A strided tensor has no physical byte range: the bytes between its elements
    belong to other elements of the allocation. Refusing is the honest answer --
    packing it instead would place values at positions a later strided read does
    not look at, which reads as silently wrong data rather than an error.
    """
    if not bool(var.is_contiguous()):
        raise ValueError(
            "set_: cannot materialize %s with strides %s as bytes; a storage "
            "can only be read from a physically contiguous tensor"
            % (tuple(var.shape), tuple(var.stride())))
    nbytes = int(var.numel()) * _storage_dsize(var)
    if _storage_dsize(var) == 1:
        return var.reshape(-1)
    return _owner.jt.reinterpret_view(var, (nbytes,), "uint8")


def _strided_index(size, stride, base):
    """The flat gather a strided view of `size`/`stride` performs, shifted by `base`."""
    idx = None
    for d in range(len(size)):
        ar = _owner.jt.arange(size[d], dtype="int64") * stride[d]
        shp = [1] * len(size)
        shp[d] = size[d]
        ar = ar.reshape(shp)
        idx = ar if idx is None else idx + ar
    if base:
        idx = idx - base
    return idx.reshape(-1)


def _set_(self, source=None, storage_offset=0, size=None, stride=None):
    """torch.Tensor.set_ -- re-point this tensor at `source`'s storage.

    `source` may be a tensor or storage. Tensor sources alias the source
    allocation and preserve its view offset and stride. Tensor sources must
    have the same dtype as the destination, matching PyTorch's dtype check.
    Storage sources use byte-addressed offsets and retain the requested layout.

    A *storage* is byte-addressed from the allocation's origin, exactly as in
    torch: `storage_offset` and `stride` count elements of `self.dtype` and the
    bytes of those elements are read. A whole-storage request (`size ==
    (nbytes,)`, stride `(1,)`, offset 0) -- what vLLM-Omni's residency manager
    takes to snapshot a group -- yields the owning tensor's bytes placed at its
    own `storage_offset()`. Only that shard's bytes have a Python handle here;
    the rest of a shared allocation does not, which is why each group is
    materialized from the tensor that owns its storage.
    """
    if source is None:
        target = get_install_context(_owner.jt).target_namespace
        empty = target.empty((0,), dtype=self.dtype, device=self.device)
        self._update(empty)
        return self
    source_tensor = isinstance(source, _NativeVar)
    if hasattr(source, "_untyped_storage") and getattr(source, "_untyped_storage", None) is not None:
        source = source._untyped_storage
        source_tensor = False
    base = getattr(source, "_var", source)
    if not isinstance(base, _NativeVar):
        name = _argument_type_name(source)
        detail = f"      didn't match because some of the arguments have invalid types: (!{name}!)\n"
        layout = "int storage_offset, tuple of ints size, tuple of ints stride = None"
        raise TypeError(
            f"set_() received an invalid combination of arguments - got ({name}), but expected one of:\n"
            f" * ()\n{detail} * (torch.Storage source)\n{detail} * (torch.Storage source, {layout})\n"
            f" * (Tensor source)\n{detail} * (Tensor source, {layout})\n")
    # A storage exposes `nbytes` as a method, a Tensor as a property: the
    # native VarHolder binds it with @pyjt(__get__nbytes). Calling it
    # unconditionally made `set_` raise "'int' object is not callable" for
    # every Tensor source, which is half the sources the signature accepts.
    raw_nbytes = getattr(source, "nbytes", None)
    is_storage = callable(raw_nbytes)
    if is_storage:
        raw_nbytes = raw_nbytes()
    nbytes = int(raw_nbytes) if raw_nbytes is not None else None
    if source_tensor and _jittor_dtype_name(base.dtype) != _jittor_dtype_name(self.dtype):
        names = {
            "float32": "float", "float64": "double", "float16": "Half",
            "int64": "long int", "int32": "int", "uint8": "unsigned char",
            "int8": "signed char", "bool": "bool",
        }
        source_name = names.get(_jittor_dtype_name(base.dtype), _jittor_dtype_name(base.dtype))
        target_name = names.get(_jittor_dtype_name(self.dtype), _jittor_dtype_name(self.dtype))
        raise RuntimeError(
            "Could not set tensor of type %s to a tensor of type %s"
            % (source_name, target_name)
        )
    if size is None:
        size = tuple(int(s) for s in base.shape)
    else:
        size = tuple(int(s) for s in size)
    if stride is None:
        stride = tuple(int(s) for s in base.stride())
    else:
        stride = tuple(int(s) for s in stride)
    if source_tensor and storage_offset == 0 and size == tuple(int(s) for s in base.shape) \
            and stride == tuple(int(s) for s in base.stride()):
        storage_offset = int(base._storage_offset())
    whole_storage = is_storage and size == (nbytes,) and stride == (1,) \
        and not int(storage_offset)
    if whole_storage:
        start = int(base._storage_offset()) * _storage_dsize(base)
        member = _as_byte_view(base)
        if start + int(member.numel()) > int(nbytes):
            raise ValueError(
                "set_: %d byte(s) of storage are too few for the %d element(s) "
                "starting at offset %d of %s"
                % (int(nbytes), base.numel(), int(base._storage_offset()),
                   tuple(base.shape)))
        with _new_scope(base, base.device):
            image = _owner.jt.zeros((int(nbytes),), "uint8")
        if int(member.numel()):
            image[start : start + int(member.numel())] = member
        result = image
    elif is_storage:
        # Byte-addressed read: `storage_offset`/`stride` are in elements of this
        # tensor's dtype, so the addressed range is [lo, hi] *elements* from the
        # offset, i.e. [(offset+lo)*dsize, (offset+hi+1)*dsize) *bytes*, and the
        # gather then walks that span with no further offset.
        dsize = self.element_size()
        lo = hi = 0
        for s, st in zip(size, stride):
            if s <= 0:
                continue
            span = (s - 1) * st
            if span >= 0:
                hi += span
            else:
                lo += span
        start = (int(storage_offset) + lo) * dsize
        n = (hi - lo + 1) * dsize
        if start < 0 or start + n > int(nbytes):
            raise ValueError(
                "set_: sizes %s, strides %s, storage_offset %d are too large for "
                "the %d byte(s) this storage holds (the view would span "
                "[%d, %d] bytes)"
                % (size, stride, int(storage_offset), int(nbytes), start, start + n - 1))
        # These byte addresses count from the allocation's origin, and so does
        # `nbytes`, but the bytes with a Python handle here are only the
        # carrier's own: they *begin* at `base._storage_offset()`. Slicing them
        # with an origin-relative address is off by exactly that offset, so a
        # fused weight's tail re-read from its own storage sliced past the end
        # and the gather below then indexed an empty tensor -- the out-of-bounds
        # read `as_strided`'s check exists to refuse, arrived at the long way.
        view = _as_byte_view(base)
        origin = int(base._storage_offset()) * _storage_dsize(base)
        avail = int(view.numel())
        if start < origin or start + n > origin + avail:
            raise ValueError(
                "set_: bytes [%d, %d) of this storage are outside the tensor "
                "that carries it (its own are [%d, %d)); the rest of a shared "
                "allocation has no handle here and cannot be read from it"
                % (start, start + n, origin, origin + avail))
        seg = view[start - origin : start - origin + n]
        flat = (seg.view(self.dtype) if dsize != 1 else seg).reshape(-1)
        dense = _dense_strides(size)
        is_contiguous = (
            lo == 0
            and all(s <= 1 or st == ds for s, st, ds in zip(size, stride, dense))
        )
        if not size:
            result = flat[:1].reshape(())
        elif any(s == 0 for s in size):
            with _new_scope(flat, flat.device):
                result = _owner.jt.empty(size, self.dtype)
        elif is_contiguous:
            numel = 1
            for s in size:
                numel *= int(s)
            result = flat[:numel].reshape(size)
        else:
            with _new_scope(flat, flat.device):
                idx = _strided_index(size, stride, lo)
            result = flat[idx].reshape(size)
    else:
        result = base.as_strided(size, stride, int(storage_offset))
    self._update(result)
    return self


def _dense_strides(size):
    """Row-major strides for `size`, innermost last."""
    strides = [1] * len(size)
    for d in range(len(size) - 2, -1, -1):
        strides[d] = strides[d + 1] * size[d + 1]
    return strides


def _as_strided_storage_base(tensor):
    cur = tensor
    seen = set()
    while isinstance(cur, _NativeVar):
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        base_fn = getattr(cur, "_storage_view_base_object", None) or getattr(cur, "_view_base_object", None)
        nxt = base_fn() if callable(base_fn) else None
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur


def _as_strided(self, size, stride, storage_offset=None):
    size = [int(s) for s in size]
    stride = [int(s) for s in stride]
    if any(st < 0 for st in stride):
        raise RuntimeError(
            f"as_strided: Negative strides are not supported at the moment, got strides: {stride}")
    base = _as_strided_storage_base(self)
    phys_numel = int(self._physical_storage_numel())
    use_base = (
        base is not self
        and self._storage_view_is_physical()
        and _jittor_dtype_name(base.dtype) == _jittor_dtype_name(self.dtype)
        and int(base._storage_offset()) == 0
        and base._storage_is_contiguous()
        and int(base.numel()) == phys_numel
    )
    self_offset = int(self.storage_offset())
    storage_offset = self_offset if storage_offset is None else int(storage_offset)
    n = int(base.numel()) if use_base else phys_numel
    empty = any(s == 0 for s in size)
    lo = storage_offset
    hi = lo + sum((s - 1) * st for s, st in zip(size, stride) if s > 0)
    if lo < 0 or (not empty and hi >= n):
        raise ValueError(
            "as_strided: sizes %s, strides %s, storage_offset %d are too large "
            "for the %d element(s) this tensor can address (the view would span "
            "[%d, %d])" % (tuple(size), tuple(stride), storage_offset, n, lo, hi))
    # Native zero-copy strided storage view over the underlying physical
    # allocation for all non-negative strides (both empty and non-empty),
    # preserving caller grad history, shared version counters, and write-through.
    if use_base:
        view = base._strided_view_from(
            self,
            size,
            stride,
            storage_offset,
            [int(st) for st in self.stride()],
            self_offset,
        )
    elif (
        int(self._storage_offset()) == 0
        and self._storage_is_contiguous()
        and int(self.numel()) == phys_numel
    ):
        view = self._strided_view(size, stride, storage_offset)
    else:
        view = self._strided_view_in_allocation(
            size,
            stride,
            storage_offset,
            [int(st) for st in self.stride()],
            self_offset,
            phys_numel,
        )
    if empty:
        view._jittor_torch_meta_layout = (tuple(stride), int(storage_offset))
    return view


def _torch_where(self, *args):
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _jt_var_where = _native['_jt_var_where']
    if len(args) == 2:
        condition, other = args
        return _owner._torch_where_select(condition, self, other)
    return _jt_var_where(self, *args)


def _is_repeat_int(value):
    return (
        (not isinstance(value, bool) and hasattr(type(value), "__index__"))
        or (
            isinstance(value, _owner.jt.Var)
            and value.ndim == 0
            and value.dtype.is_int()
            and not value.dtype.is_bool()
        )
    )


def _parse_repeat_dims(fn_name, arg_name, args, kwargs):
    if not args:
        if arg_name not in kwargs:
            raise TypeError(f'{fn_name}() missing 1 required positional arguments: "{arg_name}"')
        target = kwargs.pop(arg_name)
        if kwargs:
            bad = next(iter(kwargs))
            raise TypeError(f"{fn_name}() got an unexpected keyword argument {bad!r}")
        if not isinstance(target, (tuple, list)):
            raise TypeError(
                f"{fn_name}(): argument '{arg_name}' must be tuple of ints, not {type(target).__name__}"
            )
        items = target
        pos_str = ""
    else:
        if arg_name in kwargs:
            raise TypeError(f"{fn_name}() got multiple values for argument '{arg_name}'")
        if kwargs:
            bad = next(iter(kwargs))
            raise TypeError(f"{fn_name}() got an unexpected keyword argument {bad!r}")
        pos_str = " (position 1)"
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            items = args[0]
        elif len(args) == 1 and not _is_repeat_int(args[0]):
            raise TypeError(
                f"{fn_name}(): argument '{arg_name}'{pos_str} must be tuple of ints, not {type(args[0]).__name__}"
            )
        else:
            items = args
    parsed = []
    for idx, item in enumerate(items):
        if not _is_repeat_int(item):
            raise TypeError(
                f"{fn_name}(): argument '{arg_name}'{pos_str} must be tuple of ints, "
                f"but found element of type {type(item).__name__} at pos {idx}"
            )
        parsed.append(item)
    return tuple(parsed)


def _tile(self, *dims, **kwargs):
    parsed = _parse_repeat_dims("tile", "dims", dims, kwargs)
    if not parsed:
        return self.clone()
    from jittor.ops.shape_transforms import repeat as _native_repeat
    return _native_repeat(self, parsed)


def _repeat(self, *repeats, **kwargs):
    parsed = _parse_repeat_dims("repeat", "repeats", repeats, kwargs)
    if len(parsed) < self.ndim:
        raise RuntimeError(
            "Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor"
        )
    if not parsed:
        return self.clone()
    from jittor.ops.shape_transforms import repeat as _native_repeat
    return _native_repeat(self, parsed)


def _normalize_native_op_kwargs(op_key, args, kwargs, out_target=None):
    """Normalize Torch keyword aliases for native delegates without bloating native_api."""
    kwargs = dict(kwargs)
    if op_key == "unsqueeze":
        if "axis" in kwargs:
            if "dim" in kwargs or len(args) > 1:
                raise TypeError("unsqueeze received dim more than once")
            kwargs["dim"] = kwargs.pop("axis")
        if "input" in kwargs:
            if args or "x" in kwargs:
                raise TypeError("unsqueeze received input more than once")
            args = (kwargs.pop("input"),)
        return args, kwargs, out_target
    if op_key in ("pow", "rsqrt", "sqrt"):
        out_target = kwargs.pop("out", None)
        if "input" in kwargs:
            if args or "x" in kwargs:
                raise TypeError("%s received input more than once" % op_key)
            args = (kwargs.pop("input"),)
    if op_key == "pow" and "exponent" in kwargs:
        if len(args) > 1 or "y" in kwargs:
            raise TypeError("pow received exponent more than once")
        if args:
            args += (kwargs.pop("exponent"),)
        else:
            kwargs["y"] = kwargs.pop("exponent")
    return args, kwargs, out_target


def _unsqueeze(self, *args, **kwargs):
    if "axis" in kwargs:
        return get_install_context(_owner.jt).target_namespace.unsqueeze(self, *args, **kwargs)
    return _NativeVar.unsqueeze(self, *args, **kwargs)


_AUTOCAST_MATMUL_DTYPES = frozenset(("float16", "bfloat16", "float32"))


def _tensor_device_type(t):
    dev = getattr(t, "device", None)
    if dev is not None:
        return getattr(dev, "type", None) or str(dev).split(":")[0]
    backend = int(getattr(t, "placement_backend", -1))
    if backend == 0:
        return "cpu"
    if backend > 0:
        return "npu" if getattr(_owner.jt.compiler, "has_acl", 0) else "cuda"
    return ("npu" if getattr(_owner.jt.compiler, "has_acl", 0) else "cuda") if _owner.jt.flags.use_cuda else "cpu"


def _prepare_matmul_operands(*tensors, out=None):
    """Validate matmul-family operand devices/dtypes and normalize autocast operands."""
    vars_ = [t for t in tensors if isinstance(t, _NativeVar)]
    if not vars_:
        return tensors
    first = vars_[0]
    first_dt = _jittor_dtype_name(first.dtype)
    first_dev = getattr(first, "device", None)
    for t in vars_[1:]:
        t_dev = getattr(t, "device", None)
        if first_dev is not None and t_dev is not None and t_dev != first_dev:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, "
                f"{first_dev} and {t_dev}!"
            )
    if out is not None:
        if not isinstance(out, _NativeVar):
            raise TypeError("out must be a tensor")
        out_dev = getattr(out, "device", None)
        if first_dev is not None and out_dev is not None and out_dev != first_dev:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, "
                f"{first_dev} and {out_dev}!"
            )
        for t in vars_[1:]:
            dt = _jittor_dtype_name(t.dtype)
            if dt != first_dt:
                raise RuntimeError(
                    f"expected mat1 and mat2 to have the same dtype, but got: {first_dt} != {dt}"
                )
        out_dt = _jittor_dtype_name(out.dtype)
        if out_dt != first_dt:
            raise RuntimeError(
                f"Expected out tensor to have dtype {first_dt}, but got {out_dt} instead"
            )
        return tensors
    from ...amp import _autocast_state, autocast_configured_dtype
    dev_type = _tensor_device_type(first)
    if (bool(_autocast_state.enabled.get(dev_type, False))
            and all(_jittor_dtype_name(t.dtype) in _AUTOCAST_MATMUL_DTYPES for t in vars_)):
        target_dt = autocast_configured_dtype(dev_type)
        if target_dt in _AUTOCAST_MATMUL_DTYPES:
            return tuple(
                t.cast(target_dt) if (isinstance(t, _NativeVar) and _jittor_dtype_name(t.dtype) != target_dt) else t
                for t in tensors
            )
        return tensors
    for t in vars_[1:]:
        dt = _jittor_dtype_name(t.dtype)
        if dt != first_dt:
            raise RuntimeError(
                f"expected mat1 and mat2 to have the same dtype, but got: {first_dt} != {dt}"
            )
    return tensors


def _check_matmul_dtypes(*tensors, out=None):
    return _prepare_matmul_operands(*tensors, out=out)


def _prepare_matmul_native_args(op_key, args, kwargs, out_target, implementation, tensor_type):
    if kwargs:
        kwargs = dict(kwargs)
        out_target = kwargs.pop("out", out_target)
        kw_order = (
            ("input", "batch1", "batch2") if op_key == "baddbmm"
            else ("input", "other") if op_key == "matmul"
            else ("input", "mat2")
        )
        for pos, name in enumerate(kw_order):
            if name in kwargs:
                if len(args) > pos:
                    raise TypeError("%s received %s more than once" % (op_key, name))
                if len(args) == pos:
                    args += (kwargs.pop(name),)
    n_ops = 3 if op_key == "baddbmm" else 2
    if out_target is not None:
        from ..core import _check_out_autograd
        _check_out_autograd(op_key, out_target, inputs=args[:n_ops])
    if args:
        head = _prepare_matmul_operands(*args[:n_ops], out=out_target)
        args = tuple(head) + args[n_ops:]
    fast_val = None
    if out_target is not None:
        from ..core import _write_tensor_out
        from ...frontend import tensor_frontend
        like = next((a for a in args if isinstance(a, _NativeVar)), None)
        with tensor_frontend(tensor_type, like=like, default_placement=False),                 _owner.jt.flag_scope(amp_reg=_owner.jt.amp_flags.disabled):
            res = implementation(*args, **kwargs)
            fast_val = _write_tensor_out(out_target, res, op_key, inputs=args[:n_ops])
    elif op_key == "matmul" and not kwargs and len(args) == 2:
        direct = getattr(implementation, "_frontend_batched_matmul", None)
        if direct is not None:
            fast_val = direct(*args, tensor_type)
    return args, kwargs, out_target, fast_val


def _wrap_matmul_fallback(fn):
    def _checked_matmul(self, other):
        self, other = _prepare_matmul_operands(self, other)
        return fn(self, other)
    _checked_matmul.__name__ = getattr(fn, "__name__", "__matmul__")
    return _checked_matmul


def _torch_squeeze(input, dim=None):
    return _squeeze(input, dim)


def _squeeze(self, dim=None):
    import operator as _operator
    if type(dim) is int and dim == 0 and self.ndim > 1 and _owner.jt.flags.no_grad:
        if self.shape[0] != 1:
            return self
        fast = _owner.jt.core._fast_getitem(self, 0)
        if fast is not NotImplemented:
            return fast
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _native_squeeze = _native['_native_squeeze']
    if dim is None:
        out = _native_squeeze(self)
        logical_0d = all(int(s) == 1 for s in self.shape)
        if logical_0d:
            out._torch_0d = True
        return out
    dims = dim if isinstance(dim, (tuple, list)) else (dim,)
    nd = self.ndim
    lo, hi = (-1, 0) if nd == 0 else (-nd, nd - 1)
    seen = set()
    norm_list = []
    for raw_d in dims:
        d = _operator.index(raw_d)
        if d < lo or d > hi:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{lo}, {hi}], but got {d})"
            )
        nd_d = 0 if nd == 0 else (d if d >= 0 else d + nd)
        if nd_d in seen:
            raise RuntimeError(f"dim {d} appears multiple times in the list of dims")
        seen.add(nd_d)
        norm_list.append(nd_d)
    if nd == 0:
        return self
    # Keep only the dims whose size is 1 (torch silently ignores the rest).
    # Remove from highest index to lowest so earlier removals don't shift later indices.
    norm = sorted(norm_list, reverse=True)
    out = self
    for d in norm:
        if 0 <= d < out.ndim and out.shape[d] == 1:
            out = _native_squeeze(out, d)
    removed = {d for d in norm if 0 <= d < nd and self.shape[d] == 1}
    if len(removed) == nd:
        out._torch_0d = True
    return out


def _baddbmm(self, batch1, batch2, *, beta=1, alpha=1):
    self, batch1, batch2 = _prepare_matmul_operands(self, batch1, batch2)
    res = _owner.jt.matmul(batch1, batch2)
    if alpha != 1:
        res = res * alpha
    if beta == 0:
        return res
    return beta * self + res


_FLOAT_MAX = {
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float32": 3.4028234663852886e38,
    "float64": 1.7976931348623157e308,
}


class _InplaceVersionErrorOnBackward(_owner.jt.Function):
    """Preserve forward value while raising PyTorch's inplace-version error on backward."""

    def execute(self, value, *_anchors):
        out = value.copy()
        out.start_grad()
        return out

    def grad(self, grad_out):
        raise RuntimeError(
            "one of the variables needed for gradient computation has been "
            "modified by an inplace operation"
        )


class _CheckSavedVersions(_owner.jt.Function):
    """Verify saved operand storage versions during backward (e.g. cast-promoted paths)."""

    def __init__(self, checks):
        super().__init__()
        self._checks = checks

    def execute(self, value):
        out = value.detach()
        out.start_grad()
        return out

    def grad(self, grad_out):
        for tensor, expected_ver in self._checks:
            if tensor._version != expected_ver:
                raise RuntimeError(
                    "one of the variables needed for gradient computation has been "
                    "modified by an inplace operation"
                )
        return grad_out


def _tensors_share_storage(a, b):
    from ..core import _storage_root_tensor
    if a is b:
        return True
    if _storage_root_tensor(a) is _storage_root_tensor(b):
        return True
    if not (getattr(a, "_is_meta", False) or getattr(b, "_is_meta", False)):
        pa = getattr(a, "_mem_ptr_now", 0) or 0
        pb = getattr(b, "_mem_ptr_now", 0) or 0
        if pa and pb and pa == pb:
            return True
    return False


def _coerce_baddbmm_scalar(val, target_dt, name):
    import math as _math
    import numpy as _np

    if isinstance(val, _NativeVar):
        if val.ndim != 0 or val.requires_grad:
            raise TypeError(
                f"baddbmm_() expects a scalar or non-differentiable 0-D Tensor for {name}"
            )
        val = val.item()
    if not isinstance(val, (bool, int, float, complex)):
        raise TypeError(f"baddbmm_() expects a numeric scalar for {name}")
    if target_dt.startswith("complex"):
        cval = complex(val)
        if target_dt == "complex64":
            limit = _FLOAT_MAX["float32"]
            if ((_math.isfinite(cval.real) and abs(cval.real) > limit)
                    or (_math.isfinite(cval.imag) and abs(cval.imag) > limit)):
                raise RuntimeError(
                    f"value {val} cannot be converted to type {target_dt} without overflow"
                )
        return cval
    if isinstance(val, complex):
        if val.imag != 0:
            raise RuntimeError(
                f"value cannot be converted to type {target_dt} without losing imaginary part"
            )
        val = val.real
    if target_dt.startswith("uint"):
        if isinstance(val, float):
            if not _math.isfinite(val) or val < 0:
                raise RuntimeError(
                    f"value {val} cannot be converted to type {target_dt} without overflow"
                )
            val = int(val)
        else:
            val = int(val)
        info = _np.iinfo(_np.dtype(target_dt))
        modulus = int(info.max) + 1
        if -modulus < val < 0:
            return val + modulus
        if val < 0 or val > int(info.max):
            raise RuntimeError(
                f"value {val} cannot be converted to type {target_dt} without overflow"
            )
        return val
    if target_dt.startswith("int"):
        if isinstance(val, float):
            if not _math.isfinite(val):
                raise RuntimeError(
                    f"value {val} cannot be converted to type {target_dt}"
                )
            val = int(val)
        else:
            val = int(val)
        info = _np.iinfo(_np.dtype(target_dt))
        if val < int(info.min) or val > int(info.max):
            raise RuntimeError(
                f"value {val} cannot be converted to type {target_dt} without overflow"
            )
        return val
    fval = float(val)
    # FP16/BF16 baddbmm accumulates in FP32, so scalar range follows FP32.
    check_dt = "float32" if target_dt in ("float16", "bfloat16") else target_dt
    limit = _FLOAT_MAX.get(check_dt)
    if limit is not None and _math.isfinite(fval) and abs(fval) > limit:
        raise RuntimeError(
            f"value {val} cannot be converted to type {target_dt} without overflow"
        )
    return fval


def _baddbmm_(self, batch1, batch2, *, beta=1, alpha=1):
    from jittor._core.var import device_scope_like
    from ..core import _check_elementwise_overlap

    if not isinstance(batch1, _NativeVar) or not isinstance(batch2, _NativeVar):
        raise TypeError("baddbmm_() expects Tensor arguments for batch1 and batch2")
    self_dt = _jittor_dtype_name(self.dtype)
    if self_dt == "bool":
        raise NotImplementedError('"baddbmm_" not implemented for Bool')
    if batch1.ndim != 3:
        raise RuntimeError(f"batch1 must be a 3D tensor, got {batch1.ndim}D")
    if batch2.ndim != 3:
        raise RuntimeError(f"batch2 must be a 3D tensor, got {batch2.ndim}D")
    b1, m, k1 = (int(d) for d in batch1.shape)
    b2, k2, n = (int(d) for d in batch2.shape)
    if b1 != b2 or k1 != k2:
        raise RuntimeError(
            f"Expected batch1 and batch2 to have matching batch and inner dimensions, "
            f"got {tuple(batch1.shape)} and {tuple(batch2.shape)}"
        )
    if tuple(self.shape) != (b1, m, n):
        raise RuntimeError(
            f"Bad in-place call: input tensor size {list(self.shape)} and "
            f"output tensor size {[b1, m, n]} should match"
        )
    if self.device != batch1.device or self.device != batch2.device:
        raise RuntimeError(
            f"Expected all tensors to be on the same device, got {self.device}, "
            f"{batch1.device}, and {batch2.device}"
        )
    if self.dtype != batch1.dtype or self.dtype != batch2.dtype:
        raise RuntimeError(
            f"Input dtypes must be the same, got: input {self.dtype}, "
            f"batch1: {batch1.dtype}, batch2: {batch2.dtype}"
        )
    beta_val = _coerce_baddbmm_scalar(beta, self_dt, "beta")
    alpha_val = _coerce_baddbmm_scalar(alpha, self_dt, "alpha")
    _check_elementwise_overlap(self, None, "baddbmm_")
    self._check_inplace_autograd()
    if self.requires_grad and not _owner.jt.flags.no_grad and self._view_base_is_trainable_leaf():
        raise RuntimeError(
            "a view of a leaf Variable that requires grad is being used in an in-place operation."
        )
    has_grad = not _owner.jt.flags.no_grad and (
        self.requires_grad or batch1.requires_grad or batch2.requires_grad
    )
    alias_b1 = _tensors_share_storage(self, batch1)
    alias_b2 = _tensors_share_storage(self, batch2)
    saved_alias_mutated = (
        has_grad
        and (
            (batch2.requires_grad and alias_b1)
            or (batch1.requires_grad and alias_b2)
        )
    )
    recv_self = _inplace_view_input(self)
    saved_self = recv_self.clone() if (has_grad and (self.requires_grad or beta_val != 0)) else recv_self
    # Only snapshot operands that genuinely alias the destination so independent
    # operands retain native saved-tensor version tracking across post-forward writes.
    saved_b1 = batch1.clone() if (has_grad and alias_b1) else batch1
    saved_b2 = batch2.clone() if (has_grad and alias_b2) else batch2
    low_precision = self_dt in ("float16", "bfloat16")
    version_checks = []
    if has_grad and not saved_alias_mutated and (low_precision or b1 == 0 or m == 0 or n == 0 or k1 == 0):
        if batch2.requires_grad and not alias_b1:
            version_checks.append((batch1, batch1._version))
        if batch1.requires_grad and not alias_b2:
            version_checks.append((batch2, batch2._version))
    with device_scope_like(self, prefer_reference=True), _owner.jt.flag_scope(
        amp_reg=_owner.jt.amp_flags.disabled
    ):
        if b1 == 0 or m == 0 or n == 0:
            res = _owner.jt.empty(self.shape, self.dtype)
            if has_grad:
                res = _owner.jt.ternary(_owner.jt.zeros(self.shape, dtype="bool"), saved_self, res)
                if saved_b1.requires_grad:
                    res = res + saved_b1.sum() * 0
                if saved_b2.requires_grad:
                    res = res + saved_b2.sum() * 0
        elif k1 == 0:
            if beta_val == 0:
                res = _owner.jt.zeros(self.shape, self.dtype)
                if not _owner.jt.flags.no_grad and self.requires_grad:
                    res = _owner.jt.ternary(
                        _owner.jt.zeros(self.shape, dtype="bool"), saved_self, res
                    )
            elif beta_val == 1:
                res = saved_self.clone()
            elif low_precision:
                res = (saved_self.float32() * beta_val).cast(self_dt)
            else:
                res = saved_self * beta_val
            if has_grad:
                if saved_b1.requires_grad:
                    res = res + saved_b1.sum() * 0
                if saved_b2.requires_grad:
                    res = res + saved_b2.sum() * 0
        else:
            if low_precision:
                prod = _owner.jt.matmul(saved_b1.float32(), saved_b2.float32())
                if alpha_val != 1.0:
                    prod = prod * alpha_val
                if beta_val == 0.0:
                    res = prod.cast(self_dt)
                elif beta_val == 1.0:
                    res = (saved_self.float32() + prod).cast(self_dt)
                else:
                    res = (saved_self.float32() * beta_val + prod).cast(self_dt)
            else:
                prod = _owner.jt.matmul(saved_b1, saved_b2)
                if alpha_val != 1:
                    prod = prod * alpha_val
                if beta_val == 0:
                    res = prod
                elif beta_val == 1:
                    res = saved_self + prod
                else:
                    res = saved_self * beta_val + prod
            if beta_val == 0 and not _owner.jt.flags.no_grad and self.requires_grad:
                res = _owner.jt.ternary(
                    _owner.jt.zeros(self.shape, dtype="bool"), saved_self, res
                )
        if saved_alias_mutated:
            res = _InplaceVersionErrorOnBackward.apply(res, saved_b1, saved_b2)
        elif version_checks:
            res = _CheckSavedVersions(version_checks)(res)
    return _write_inplace_arithmetic_result(self, res, fresh_result=True)


_BITWISE_INPLACE_DTYPES = frozenset((
    "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
))
_BITWISE_SHIFT_OPS = frozenset(("bitwise_left_shift_", "bitwise_right_shift_"))
_INT_BITWIDTH = {
    "int8": 8, "uint8": 8,
    "int16": 16, "uint16": 16,
    "int32": 32, "uint32": 32,
    "int64": 64, "uint64": 64,
}
_SIGNED_TO_UNSIGNED = {
    "int8": "uint8",
    "int16": "uint16",
    "int32": "uint32",
    "int64": "uint64",
}


def _shape_broadcasts_into(target_shape, other_shape):
    if len(other_shape) > len(target_shape):
        return False
    pad = len(target_shape) - len(other_shape)
    for t_dim, o_dim in zip(target_shape[pad:], other_shape):
        if o_dim != 1 and o_dim != t_dim:
            return False
    return True


def _inplace_bitwise(self, other, op_name):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _inplace_bitwise, other, op_name)
    import numpy as _np
    from jittor._core.var import device_scope_like
    from ..core import _check_elementwise_overlap, _promote_pair, _can_cast_names

    is_shift = op_name in _BITWISE_SHIFT_OPS
    self_dt = _jittor_dtype_name(self.dtype)
    if self_dt not in _BITWISE_INPLACE_DTYPES or (is_shift and self_dt == "bool"):
        raise NotImplementedError(f'"{op_name}" not implemented for {self.dtype}')
    is_meta = bool(getattr(self, "_is_meta", False))
    shift_scalar_int = None
    if isinstance(other, _NativeVar):
        other_dt = _jittor_dtype_name(other.dtype)
        if other_dt not in _BITWISE_INPLACE_DTYPES:
            raise NotImplementedError(f'"{op_name}" not implemented for {other.dtype}')
        if not _shape_broadcasts_into(
            tuple(int(s) for s in self.shape),
            tuple(int(s) for s in other.shape),
        ):
            raise RuntimeError(
                f"output with shape {list(self.shape)} doesn't match the broadcast shape "
                f"for operand shape {list(other.shape)}"
            )
        if other.device != self.device:
            if other.ndim == 0 and other.device.type == "cpu":
                if is_meta:
                    namespace = get_install_context(_owner.jt).target_namespace
                    other = namespace.empty((), dtype=other.dtype, device="meta")
                else:
                    other = other.to(self.device)
            else:
                raise RuntimeError(
                    f"Expected all tensors to be on the same device, got {self.device} and {other.device}"
                )
        if (self_dt in _WIDE_UNSIGNED_DTYPES or other_dt in _WIDE_UNSIGNED_DTYPES) and self_dt != other_dt:
            if self.ndim > 0 and other.ndim == 0:
                # A 0-D scalar tensor promotes to the higher-dimensional
                # integral target's dtype (matches PyTorch ResultTypeState).
                if self_dt == "bool" and other_dt != "bool":
                    raise RuntimeError(
                        f"result type {other_dt} can't be cast to the desired output type {self.dtype}"
                    )
                promoted = self_dt
            else:
                raise RuntimeError(
                    f"Promotion for uint16, uint32, uint64 types is not supported, "
                    f"attempted to promote {self_dt} and {other_dt}"
                )
        else:
            promoted = _promote_pair(self_dt, other_dt)
        if not _can_cast_names(promoted, self_dt):
            raise RuntimeError(
                f"result type {promoted} can't be cast to the desired output type {self.dtype}"
            )
        _check_elementwise_overlap(self, other, op_name)
        lhs = self.cast(promoted) if self_dt != promoted else self
        rhs = other.cast(promoted) if other_dt != promoted else other
    elif isinstance(other, bool):
        _check_elementwise_overlap(self, None, op_name)
        lhs = self
        if is_shift:
            shift_scalar_int = int(other)
        if is_meta:
            rhs = other if self_dt == "bool" else int(other)
        else:
            with _owner.jt.flag_scope(auto_convert_64_to_32=0), \
                 device_scope_like(self, prefer_reference=True):
                rhs = _owner.jt.array(_np.asarray(int(other) if is_shift else other, dtype=self_dt))
    elif isinstance(other, int):
        if self_dt == "bool":
            raise RuntimeError(
                "result type Long can't be cast to the desired output type Bool"
            )
        if not (-(1 << 63) <= other < (1 << 64)):
            raise OverflowError("Python int too large to convert to C long")
        _check_elementwise_overlap(self, None, op_name)
        lhs = self
        if is_shift:
            shift_scalar_int = other
            bw = _INT_BITWIDTH[self_dt]
            clamped = other if (0 <= other < bw) else 0
            if is_meta:
                rhs = clamped
            else:
                with _owner.jt.flag_scope(auto_convert_64_to_32=0), \
                     device_scope_like(self, prefer_reference=True):
                    rhs = _owner.jt.array(_np.asarray(clamped, dtype=self_dt))
        else:
            if -(1 << 63) <= other < (1 << 63):
                # Bitwise ops have no carry across bits, so truncating a signed
                # 64-bit scalar to self_dt produces the exact two's-complement bits
                # of promoting to int64 and casting back to self_dt.
                scalar = _np.asarray(other, dtype=_np.int64).astype(self_dt)
            else:
                scalar = _np.asarray(other, dtype=_np.uint64).astype(self_dt)
            if is_meta:
                rhs = int(scalar.item())
            else:
                with _owner.jt.flag_scope(auto_convert_64_to_32=0), \
                     device_scope_like(self, prefer_reference=True):
                    rhs = _owner.jt.array(scalar)
    elif isinstance(other, (float, complex)):
        raise RuntimeError(
            f"result type {type(other).__name__} can't be cast to the desired output type {self.dtype}"
        )
    else:
        raise TypeError(
            f"{op_name}() received an invalid combination of arguments - got ({type(other).__name__},)"
        )
    jt_mod = _owner.jt
    with jt_mod.flag_scope(auto_convert_64_to_32=0), \
         device_scope_like(self, prefer_reference=True):
        if is_shift:
            native_op = jt_mod.left_shift if op_name == "bitwise_left_shift_" else jt_mod.right_shift
            if is_meta:
                result = native_op(lhs, rhs)
            else:
                bw = _INT_BITWIDTH[self_dt]
                unsigned_dt = _SIGNED_TO_UNSIGNED.get(self_dt, self_dt)
                is_signed = self_dt in _SIGNED_TO_UNSIGNED
                if shift_scalar_int is not None:
                    if shift_scalar_int < 0:
                        result = jt_mod.zeros_like(self)
                    elif shift_scalar_int >= bw:
                        if op_name == "bitwise_right_shift_" and is_signed:
                            result = jt_mod.ternary(
                                self < 0,
                                jt_mod.full_like(self, -1),
                                jt_mod.zeros_like(self),
                            )
                        else:
                            result = jt_mod.zeros_like(self)
                    elif op_name == "bitwise_left_shift_":
                        shift_u = jt_mod.array(_np.asarray(shift_scalar_int, dtype=unsigned_dt))
                        result = jt_mod.left_shift(self.cast(unsigned_dt), shift_u).cast(self_dt)
                    else:
                        result = jt_mod.right_shift(self, rhs)
                else:
                    rhs_dt = _jittor_dtype_name(rhs.dtype)
                    rhs_i64 = rhs.int64() if rhs_dt != "uint64" else rhs
                    if rhs_dt == "uint64":
                        in_range = rhs < bw
                        too_large = rhs >= bw
                    else:
                        in_range = (rhs_i64 >= 0) & (rhs_i64 < bw)
                        too_large = rhs_i64 >= bw
                    safe_rhs = jt_mod.ternary(in_range, rhs, jt_mod.zeros_like(rhs))
                    if op_name == "bitwise_left_shift_":
                        shifted = jt_mod.left_shift(
                            self.cast(unsigned_dt), safe_rhs.cast(unsigned_dt)
                        ).cast(self_dt)
                        result = jt_mod.ternary(in_range, shifted, jt_mod.zeros_like(self))
                    else:
                        shifted = jt_mod.right_shift(self, safe_rhs.cast(self_dt))
                        if is_signed:
                            overflow_val = jt_mod.ternary(
                                self < 0,
                                jt_mod.full_like(self, -1),
                                jt_mod.zeros_like(self),
                            )
                            result = jt_mod.ternary(
                                in_range,
                                shifted,
                                jt_mod.ternary(too_large, overflow_val, jt_mod.zeros_like(self)),
                            )
                        else:
                            result = jt_mod.ternary(in_range, shifted, jt_mod.zeros_like(self))
        else:
            op = getattr(jt_mod, op_name[:-1])
            result = op(lhs, rhs)
    if _jittor_dtype_name(result.dtype) != self_dt:
        result = result.cast(self_dt)
    if tuple(self.shape) == () and tuple(result.shape) == (1,):
        result = result.reshape(())
    return _write_inplace_arithmetic_result(self, result, fresh_result=True)


def _api_bitwise_and_(self, other):
    return _inplace_bitwise(self, other, "bitwise_and_")


def _api_bitwise_or_(self, other):
    return _inplace_bitwise(self, other, "bitwise_or_")


def _api_bitwise_xor_(self, other):
    return _inplace_bitwise(self, other, "bitwise_xor_")


def _api_bitwise_left_shift_(self, other):
    return _inplace_bitwise(self, other, "bitwise_left_shift_")


def _api_bitwise_right_shift_(self, other):
    return _inplace_bitwise(self, other, "bitwise_right_shift_")


def _addmm_method(self, mat1, mat2, *, beta=1, alpha=1):
    self, mat1, mat2 = _prepare_matmul_operands(self, mat1, mat2)
    res = _owner.jt.matmul(mat1, mat2)
    if alpha != 1:
        res = res * alpha
    if beta == 0:
        return res
    return beta * self + res


def _T(self):
    nd = self.ndim
    if nd < 2:
        return self
    return self.permute(*range(nd - 1, -1, -1))


def _mT(self):
    return self.transpose(-1, -2)


def _mH(self):
    t = self.transpose(-1, -2)
    if _jittor_dtype_name(t.dtype) in ("complex64", "complex128"):
        return t.conj()
    return t


def _api_gt_(self, other):
    return _ip(self, (self > other).cast(self.dtype))


def _api_lt_(self, other):
    return _ip(self, (self < other).cast(self.dtype))


def _api_ge_(self, other):
    return _ip(self, (self >= other).cast(self.dtype))


def _api_le_(self, other):
    return _ip(self, (self <= other).cast(self.dtype))


def _api_eq_(self, other):
    return _ip(self, _torch_eq(self, other).cast(self.dtype))


def _api_ne_(self, other):
    return _ip(self, _torch_ne(self, other).cast(self.dtype))


def _api_bitwise_not_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_bitwise_not_)
    dtype = _jittor_dtype_name(self.dtype)
    if dtype == "bool":
        return _api_logical_not_(self)
    if not dtype.startswith(("int", "uint")):
        raise NotImplementedError(f'"bitwise_not" not implemented for {self.dtype}')
    return _ip(self, _owner.jt.bitwise_not(self), preserve_storage=True)


def _logical_ordered(current, other, op):
    return op(current.cast("bool"), other.cast("bool")).cast(current.dtype)


def _logical_not_ordered(current):
    return _owner.jt.logical_not(current.cast("bool")).cast(current.dtype)


def _lerp_ordered(current, end, weight):
    from ..numerical.elementwise import _compute_lerp_validated, _validate_lerp_args
    info = _validate_lerp_args(current, end, weight, inplace=True)
    return _compute_lerp_validated(current, end, weight, info, inplace=True)


def _addcmul_ordered(current, tensor1, tensor2, value):
    return current + value * (tensor1 * tensor2)


def _addcdiv_ordered(current, tensor1, tensor2, value):
    return current + value * (tensor1 / tensor2)


def _logical_inplace(self, other, op):
    if not isinstance(other, _NativeVar):
        raise TypeError(f"{op.__name__}_(): argument 'other' must be Tensor")
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _logical_ordered, other, op)
    result = op(self.cast("bool"), other.cast("bool"))
    if tuple(result.shape) != tuple(self.shape):
        raise RuntimeError(
            f"output with shape {list(self.shape)} doesn't match the broadcast shape {list(result.shape)}"
        )
    return _ip(self, result.cast(self.dtype), preserve_storage=True)


def _api_logical_or_(self, other):
    return _logical_inplace(self, other, _owner.jt.logical_or)


def _api_logical_and_(self, other):
    return _logical_inplace(self, other, _owner.jt.logical_and)


def _api_logical_xor_(self, other):
    return _logical_inplace(self, other, _owner.jt.logical_xor)


def _api_logical_not_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _logical_not_ordered)
    result = _owner.jt.logical_not(self.cast("bool"))
    return _ip(self, result.cast(self.dtype), preserve_storage=True)


def _api_true_divide_(self, other):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_true_divide_, other)
    self_dt = _jittor_dtype_name(self.dtype)
    if self_dt not in ("float16", "bfloat16", "float32", "float64", "complex64", "complex128"):
        raise RuntimeError(
            f"result type Float can't be cast to the desired output type {self.dtype}"
        )
    res = _inplace_saved_input(self, other) / other
    res_dt = _jittor_dtype_name(res.dtype)
    if res_dt.startswith("complex") and not self_dt.startswith("complex"):
        raise RuntimeError(
            f"result type Complex can't be cast to the desired output type {self.dtype}"
        )
    return _ip(self, res.cast(self.dtype))


def _api_log1p_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_log1p_)
    self._check_inplace_autograd()
    return _ip(self, _owner.jt.log1p(_inplace_saved_input(self, self)).cast(self.dtype),
               preserve_storage=True)


_EAGER_NORM_FN = None


def _var_norm(self, p="fro", dim=None, keepdims=None, *rest,
              keepdim=False, dtype=None, eps=None, **kw):
    if (dim is None and keepdims is None and not keepdim and not rest
            and dtype is None and eps is None and not kw
            and (p == 2 or p == 2.0 or p == "fro")
            and not isinstance(p, bool)
            and _owner.jt.flags.use_cuda and self.placement_backend == 1
            and not _owner.jt.compiler.has_rocm
            and not getattr(self, "_is_meta", False)
            and (_owner.jt.flags.no_grad or not self.requires_grad)
            and self.numel() > 0 and self._storage_is_contiguous()):
        dt_name = _jittor_dtype_name(self.dtype)
        if dt_name == "float32" or dt_name == "float64":
            global _EAGER_NORM_FN
            eager = _EAGER_NORM_FN
            if eager is None:
                eager = getattr(_owner.jt.core, "_try_eager_clip_grad_norm", False)
                _EAGER_NORM_FN = eager
            if eager:
                src = self
                if dt_name == "float64":
                    from jittor.linalg.norms import resolve_widen_f64_source
                    src = resolve_widen_f64_source(self)
                res_pair = eager([src], 0.0, -2.0 if dt_name == "float64" else -1.0, type(self), 2.0)
                if res_pair is not None:
                    return res_pair[0]
    # jittor's internal convention is norm(p, dim, keepdims, eps): when a
    # 4th positional eps (a non-bool number) or an explicit eps= is present,
    # this is an internal call -- delegate verbatim to the native op so its
    # eps-floor (used by misc.normalize/weightnorm to avoid div-by-zero) is
    # preserved exactly.
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _native_norm = _native['_native_norm']
    _norm_via = _native['_norm_via']
    fourth = rest[0] if rest else None
    is_internal = eps is not None or (
        isinstance(fourth, (int, float)) and not isinstance(fourth, bool))
    if is_internal:
        kdv = bool(keepdims) if keepdims is not None else keepdim
        ev = eps if eps is not None else (fourth if fourth is not None else 1e-30)
        d = -1 if dim is None else dim
        return _native_norm(self, p if p != "fro" else 2, d, kdv, ev)
    # torch convention: norm(p='fro', dim=None, keepdim=False, dtype=None)
    kd = bool(keepdims) if keepdims is not None else keepdim
    if fourth is not None:
        dtype = fourth
    return _norm_via(self, p=p, dim=dim, keepdim=kd, dtype=dtype)



def _binary_native(opname, left, right, native_api=None):
    owner = _owner
    if native_api is None:
        native_api = get_install_context(owner.jt).state["tensor_native_api"]
    if _preserve_autocast_arithmetic():
        with owner.jt.flag_scope(amp_reg=0):
            result = native_api["operators"][opname](left, right)
    else:
        result = native_api["operators"][opname](left, right)
    return owner._mark_cpu_like(result, left, right)


#: A Python scalar of these kinds against a tensor of these dtypes leaves the
#: tensor's dtype, in torch's promotion: a float against a floating tensor, an
#: int against any non-bool tensor. Everything else asks `result_type`.
_FLOATING_NAMES = frozenset(("float16", "bfloat16", "float32", "float64"))
_SCALAR_KEEPS_DTYPE = {
    float: _FLOATING_NAMES,
    int: _FLOATING_NAMES | frozenset(("uint8", "int8", "int16", "int32", "int64")),
}


def _own_dtype_name(value, native_api):
    """A Var's native dtype name, without the torch dtype object round trip.

    `.dtype` on a frontend tensor builds the torch dtype object from the native
    name, and `_jittor_dtype_name` turns it back into that name; an elementwise
    operator asked both questions for both operands, and a diffusers step makes
    thousands of them.
    """
    descriptor = native_api['_native_desc']
    if descriptor is None:
        return _jittor_dtype_name(value.dtype)
    return str(descriptor.__get__(value, type(value)))



def _move_to_accel_like(var, ref):
    dev_idx = getattr(ref, "device_id", None)
    if dev_idx is None or int(dev_idx) < 0:
        dev_idx = _owner.jt.current_device()
    return var.to_device(int(dev_idx))

def _promoting_binary(self, other, opname, reflected):
    if getattr(type(other), "_is_dtensor_class", False):
        return NotImplemented
    _check_meta_binary_devices(self, other)
    from ..numerical.batch43 import validate_promoting_binary; validate_promoting_binary(self, other, opname)
    context = get_install_context(_owner.jt)
    native_api = context.state["tensor_native_api"]
    g = context.target_namespace
    if isinstance(other, (str, bytes)):
        if reflected and opname == '__rmul__':
            if self.numel() != 1 or _jittor_dtype_name(self.dtype) not in (
                    "bool", "uint8", "int8", "int16", "int32", "int64"):
                raise TypeError(
                    "only integer tensors of a single element can be converted to an index")
            return other * int(self.item())
        return NotImplemented
    if isinstance(other, _owner.np.generic) and other.dtype.kind in "biuf":
        # A NumPy real scalar is a Python number to torch: a weak, constant
        # operand. Without this it reached the native converter as a Var
        # that requires grad (``t - np.float64(5.1)`` did).
        other = other.item()
    if isinstance(other, _owner.np.ndarray) and other.dtype.kind in "biufc":
        out = _promoting_binary(self, _ndarray_operand_var(other, self), opname, reflected)
        if isinstance(out, _NativeVar) and not bool(self.requires_grad):
            out.stop_grad()
        return out
    if isinstance(other, (complex, _owner.np.complexfloating)):
        # A Python number is a constant in Torch autograd: the result needs a
        # gradient only through ``self``, as on the real-scalar path below.
        out = _promoting_binary(self, _complex_scalar_var(other, self), opname, reflected)
        if isinstance(out, _NativeVar) and not bool(self.requires_grad):
            out.stop_grad()
        return out
    if isinstance(other, _NativeVar):
        # PyTorch permits a CPU zero-dimensional scalar to participate in a
        # CUDA tensor operation (for example ``cuda.arange(3) + x.max()``),
        # while still rejecting mixed-device non-scalar tensors. Jittor's
        # native binary operators require matching placements, so migrate only
        # the scalar operand before dispatching.
        self_scalar = getattr(self, "ndim", None) == 0
        other_scalar = getattr(other, "ndim", None) == 0
        self_cuda = bool(getattr(self, "is_cuda", False))
        other_cuda = bool(getattr(other, "is_cuda", False))
        if self_cuda != other_cuda:
            if not self_cuda and self_scalar:
                self = _move_to_accel_like(self, other)
            elif not other_cuda and other_scalar:
                other = _move_to_accel_like(other, self)
        da, db = _own_dtype_name(self, native_api), _own_dtype_name(other, native_api)
        if da == db and not da.startswith("uint"):
            out = _binary_native(opname, self, other, native_api)
            if opname in ('__pow__', '__rpow__') and da in ('float16', 'bfloat16'):
                # Native pow intentionally widens white-listed math. Torch's
                # public same-dtype power keeps its inputs' dtype; the scalar
                # base branch below reaches this path too. Repair only the
                # frontend result, retaining native math and explicit AMP.
                from ...amp import autocast_dtype
                if autocast_dtype() is None and _own_dtype_name(out, native_api) != da:
                    out = out.cast(da)
            return out
        # The CPU reduced-float mul kernel reads a scalar RHS in FP32.
        # Keep the tensor edge (including its gradient), and round only the
        # product. A scalar LHS or a CUDA device scalar follows promotion.
        if (opname == '__mul__' and not self_scalar and other_scalar
                and da == "float16" and db == "float32"
                and not self_cuda and not other_cuda and _device(self).type == "cpu"):
            if not _owner.jt.flags.no_grad and not other.is_stop_grad():
                return _half_scalar_product(self, other)
            return _binary_native(opname, self.float32(), other, native_api).cast(da)
        # `result_type`, not `_promote_pair`: a 0-dim operand promotes only
        # from a higher category, so half_tensor * tensor(2.0) stays half.
        res = _owner._dtype_to_str(g.result_type(self, other))
        a = self if da == res else self.cast(res)
        b = other if db == res else other.cast(res)
        out = _binary_native(opname, a, b)
        # native may still mis-infer (unsigned -> signed); fix it up.
        if isinstance(out, _NativeVar) and _jittor_dtype_name(out.dtype) != res:
            out = out.cast(res)
        return out
    # torch defers numeric ops against a Python sequence to the sequence's
    # own protocol: `Tensor.__mul__([x])` / `__rmul__([x])` return
    # NotImplemented, so `[x] * t` becomes list-repeat (via Tensor.__index__)
    # and `t * [x]` raises. jittor's native op would instead broadcast the
    # list into a Var (e.g. `[tok] * grid.prod()` -> Var, breaking ms-swift's
    # `_extend_tokens` list concatenation). Match torch: defer to the sequence.
    if isinstance(other, (list, tuple)):
        return NotImplemented
    if reflected and isinstance(other, (bool, int, float)):
        # For ``base ** tensor`` the Python base would be built on the host
        # while the tensor may live on the accelerator; materialize it beside
        # the tensor. Torch's weak-scalar rule then keeps a float/complex
        # tensor's dtype (float16 ** 2 stays float16), while an integer tensor
        # takes the promoted type (int32 * 1.5 is float32).
        own = _own_dtype_name(self, native_api)
        if own.startswith(("float", "bfloat", "complex")):
            scalar_dtype = own
        else:
            scalar_dtype = _owner._dtype_to_str(g.result_type(self, other))
        scalar = _owner.jt.array(other, dtype=scalar_dtype)
        if bool(getattr(self, "is_cuda", False)):
            scalar = _move_to_accel_like(scalar, self)
        elif bool(getattr(self, "is_cpu", False)) or bool(getattr(self, "_is_meta", False)):
            scalar = scalar.cpu()
        # Python numbers are constants in Torch autograd. Placement conversion
        # creates a new native Var, so stop gradients after that conversion.
        scalar.stop_grad()
        result = _promoting_binary(self, scalar, opname, reflected)
        # CUDA native binary ops may mark an output trainable even when both
        # inputs are stopped. The Python scalar contributes no autograd edge.
        if not bool(self.requires_grad):
            result.stop_grad()
        return result
    out = _binary_native(opname, self, other, native_api)
    if isinstance(other, (bool, int, float)) and isinstance(out, _NativeVar):
        # A Python number contributes no autograd edge (see the reflected
        # branch above); the native op may still mark the result trainable.
        if not bool(self.requires_grad):
            out.stop_grad()
        own = _own_dtype_name(self, native_api)
        if own in _SCALAR_KEEPS_DTYPE.get(type(other), ()):
            expected = own
        else:
            expected = _owner._dtype_to_str(g.result_type(self, other))
        if expected is not None and _own_dtype_name(out, native_api) != expected:
            out = out.cast(expected)
    return out

def _true_division(self, other, opname):
    _check_meta_binary_devices(self, other)
    if isinstance(other, _owner.np.generic) and other.dtype.kind in "biuf":
        other = other.item()
    if isinstance(other, _owner.np.ndarray) and other.dtype.kind in "biufc":
        out = _true_division(self, _ndarray_operand_var(other, self), opname)
        if isinstance(out, _NativeVar) and not bool(self.requires_grad):
            out.stop_grad()
        return out
    if isinstance(other, (complex, _owner.np.complexfloating)):
        out = _true_division(self, _complex_scalar_var(other, self), opname)
        if isinstance(out, _NativeVar) and not bool(self.requires_grad):
            out.stop_grad()
        return out
    if isinstance(other, _NativeVar):
        self_scalar = getattr(self, "ndim", None) == 0
        other_scalar = getattr(other, "ndim", None) == 0
        self_cuda = bool(getattr(self, "is_cuda", False))
        other_cuda = bool(getattr(other, "is_cuda", False))
        if self_cuda != other_cuda and (self_scalar or other_scalar):
            if self_scalar and not other_scalar:
                self = self.cuda() if other_cuda else self.cpu()
            elif other_scalar and not self_scalar:
                other = other.cuda() if self_cuda else other.cpu()
        da, db = _jittor_dtype_name(self.dtype), _jittor_dtype_name(other.dtype)
        if da == db and da.startswith(("float", "bfloat", "complex")):
            return _binary_native(opname, self, other)
        # The 0-dim tier, as in `_promoting_binary`. The quotient's dtype is
        # the promoted type alone (or the default float for an integral one):
        # promoting it with `self` again would let a 0-dim `self` back in.
        rt = _owner._dtype_to_str(
            get_install_context(_owner.jt).target_namespace.result_type(self, other))
        tgt = _truediv_target(rt, rt)
        a = self if da == tgt else self.cast(tgt)
        b = other if db == tgt else other.cast(tgt)
        out = _binary_native(opname, a, b)
        if isinstance(out, _NativeVar) and _jittor_dtype_name(out.dtype) != tgt:
            out = out.cast(tgt)
        return out
    # python sequence: defer to it (torch returns NotImplemented), matching
    # the integer-op behaviour above.
    if isinstance(other, (list, tuple)):
        return NotImplemented
    sd = _scalar_dtype_name(other)
    if sd is not None:
        # A Python scalar joins type promotion only when it is of a higher
        # category than the tensor (torch's `result_type`), so a float16 tensor
        # divided by 1.0 stays float16. Promoting the pair as if the scalar were
        # a float32 tensor turned it into float32: every diffusers ResnetBlock2D
        # ends in `/ self.output_scale_factor`, so a float16 UNet silently ran
        # in float32 from its first block and then refused SDPA for mixing a
        # float32 query with float16 keys.
        rt = _owner._dtype_to_str(
            get_install_context(_owner.jt).target_namespace.result_type(self, other))
        tgt = _truediv_target(rt, rt)
        src_dt = _jittor_dtype_name(self.dtype)
        acl_active = bool(getattr(_owner.jt.compiler, "has_acl", 0)) and bool(_owner.jt.flags.use_cuda)
        if (acl_active and opname == '__truediv__' and type(other) is float
                and other == 1.0 and src_dt in ("float16", "float32")
                and self.is_contiguous()
                and _owner.jt.core.dispatch_context([self])[0] in ("acl", "acl_legacy")):
            # A unit quotient is exact, including NaN/Inf and signed zero.
            # Copy storage as Torch does; native Var.clone would alias it.
            # Limit layout to the contiguous case verified on real ACL.
            from ...frontend import clone
            return clone(self)
        # CPU/CUDA used to widen a float32 operand to float64 here "for PyTorch
        # 1-ulp parity"; measured against torch 2.11 that is the wrong way
        # round. `x / 0.28209479177387814` for 20000 float32 `x` matches
        # `x / float32(scale)` bit for bit (0 differ) and differs from the
        # float64 route on 12615 of them: torch computes a Python float in the
        # tensor's own dtype (the weak-scalar rule the promotion above already
        # applies). Half precision still widens to float32, which is its
        # opmath, and the float64 route also cost 0.55 ms of a diffusers
        # UNet2D step on a part whose double rate is 1/64.
        calc_dt = "float32" if src_dt in ("float16", "bfloat16") else tgt
        a = self if src_dt == calc_dt else self.cast(calc_dt)
        if sd.startswith("float") or isinstance(other, _owner.np.generic):
            with _owner.jt.no_grad(), _new_scope(a, a.device):
                b = _owner.jt.array(other, dtype=calc_dt).stop_grad()
        else:
            b = other
        if (opname == "__rtruediv__" and src_dt in ("float32", "float64")
                and sd.startswith("float")):
            # torch answers `pyfloat / t` as `t_dtype(scalar) * (1 / t)`, not
            # as a division: over 20000 values that form matches it bit for
            # bit in both float32 and float64 (0 differ) while an IEEE
            # division differs on 5106 and 5109 of them. Half precision does
            # not follow it, so it keeps the division below.
            with _owner.jt.no_grad(), _new_scope(a, a.device):
                one = _owner.jt.array(1, dtype=calc_dt).stop_grad()
            out = _binary_native(
                "__mul__", b, _binary_native("__truediv__", one, a))
        else:
            out = _binary_native(opname, a, b)
        if isinstance(out, _NativeVar) and _jittor_dtype_name(out.dtype) != tgt:
            out = out.cast(tgt)
        return out
    return _binary_native(opname, self, other)


#: `src/bindings/pyjt/py_compat_fast.h`'s `_fast_binary`, once the tensor
#: installer has bound it: the common operand pairs below, built without the
#: frames. It answers None for everything else, which takes the Python path.
#: The order of `_FAST_BINARY_OPERATORS` is the code each operator passes.
_FAST_BINARY = None
_FAST_BINARY_OPERATORS = ('__add__', '__radd__', '__sub__', '__rsub__',
                          '__mul__', '__rmul__', '__truediv__', '__rtruediv__', '__mod__')


def _try_fused_neox_rope_add(cos_term, src, sin_tensor, sin_term=None):
    """Fuse ``(x * cos) + (rotate_half(x) * sin)`` into one CUDA/ACL RoPE kernel."""
    if sin_term is not None:
        from . import _canonical_concat_unoverridden
        operands = _owner.jt.core._try_neox_rope_operands(
            cos_term, sin_term, _canonical_concat_unoverridden
        )
        if operands is None:
            return None
        op_src, cos_tensor, op_sin = operands
        if (not isinstance(src, _owner.jt.Var)
                or not isinstance(sin_tensor, _owner.jt.Var)
                or op_src.var_ptr != src.var_ptr
                or op_sin.var_ptr != sin_tensor.var_ptr):
            return None
    else:
        if not isinstance(cos_term, _owner.jt.Var) or cos_term.shape != src.shape:
            return None
        if not _owner.jt.flags.no_grad and not src.is_stop_grad() and cos_term.is_stop_grad():
            return None
        cos_tensor = _owner.jt.core._neox_rope_cosine(cos_term, src)
        if cos_tensor is None:
            return None
        if not _owner.jt.flags.no_grad and not cos_tensor.is_stop_grad() and cos_term.is_stop_grad():
            return None
    from jittor._runtime.dispatch import try_dispatch
    fused = try_dispatch("nn.neox_rope.inference", src, cos_tensor, sin_tensor)
    if fused is None:
        return None
    return _owner._mark_cpu_like(fused, src)

def _modulated_ln_stamp(tensor):
    return tensor.var_ptr, tensor._saved_storage_version()


def _try_fused_mod_ln_add(mod_ln, shift):
    """Fuse ``layer_norm(x) * (1 + scale) + shift`` into one CUDA kernel."""
    jt_mod = _owner.jt
    if not isinstance(shift, jt_mod.Var) or not isinstance(mod_ln, tuple) or len(mod_ln) < 3:
        return None
    if len(mod_ln) == 4:
        x, eps, scale_expr, plain_ln_var = mod_ln
    else:
        x, eps, scale_expr = mod_ln
        plain_ln_var = None
    if not isinstance(x, jt_mod.Var) or not isinstance(scale_expr, jt_mod.Var):
        return None
    one_plus_src = getattr(scale_expr, "_jt_one_plus_src", None)
    if isinstance(one_plus_src, jt_mod.Var) and str(one_plus_src.dtype) == str(x.dtype):
        scale_tensor = one_plus_src
        one_plus = True
    else:
        scale_tensor = scale_expr
        one_plus = False
    from jittor._runtime.dispatch import try_dispatch

    if jt_mod.flags.no_grad and x._producer_unary() == "float32":
        widen = getattr(x, "_jt_widen_src", None)
        src = None
        if (widen is not None and isinstance(widen[0], jt_mod.Var)
                and _modulated_ln_stamp(widen[0]) == widen[1]
                and _jittor_dtype_name(widen[0].dtype) in ("float16", "bfloat16")):
            src = widen[0]
        else:
            inputs = x._inputs()
            if len(inputs) == 1 and _jittor_dtype_name(inputs[0].dtype) in ("float16", "bfloat16"):
                src = inputs[0]
        if src is not None:
            operands = src, scale_tensor, shift
            fused = try_dispatch("nn.layer_norm.modulated.mixed", *operands, eps,
                                 one_plus=one_plus, output_dtype="float32")
            if fused is not None:
                fused._jt_modulated_ln_cast = (
                    _modulated_ln_stamp(fused), operands,
                    tuple(map(_modulated_ln_stamp, operands)), eps, one_plus,
                )
                return _owner._mark_cpu_like(fused, x)
    fused = try_dispatch(
        "nn.layer_norm.modulated", x, scale_tensor, shift, eps,
        one_plus=one_plus, ignore_consumer=plain_ln_var,
    )
    if fused is None:
        return None
    return _owner._mark_cpu_like(fused, x)


def _tag_one_plus(var_operand, scalar_operand, out):
    if type(scalar_operand) in (int, float) and scalar_operand == 1:
        out._jt_one_plus_src = var_operand
    return out


def _try_rope_add(self, other, cos_term, sin_term, tag, reflected=False):
    if len(tag) == 2:
        return _try_fused_neox_rope_add(cos_term, tag[0], tag[1], sin_term=sin_term)
    if _autocast_state.order:
        return None
    operands = interleaved_rope.sum_operands(cos_term, sin_term, tag)
    if operands is None:
        return None
    if _jittor_dtype_name(operands[0].dtype) == "float32":
        fused = interleaved_rope.fuse(operands)
        return None if fused is None else _owner._mark_cpu_like(fused, cos_term)
    # The wide sum is a regular Tensor. Lower it if a caller narrows it back
    # to the original input dtype, keeping a single output rounding.
    fast = _FAST_BINARY
    out = fast(self, other, int(reflected)) if fast is not None else None
    if out is None:
        name = "__radd__" if reflected else "__add__"
        out = _promoting_binary(self, other, name, reflected)
    return interleaved_rope.tag_sum(out, operands)


def _mode_binary(name, left, right):
    from ...wrapper_subclass import dispatch_public_op
    public_fn = getattr(_owner.compatibility_owner(_owner.jt), name)
    return dispatch_public_op(name, (left, right), {}, public_fn)


def _plain_dense_fast_tensor(value):
    return (type(value) is _owner._DENSE_TYPE
            and not _active_threads
            and not any_torch_dispatch_mode_on_stack()
            and not getattr(value, "__dict__", {}).get("_torch_hooks"))


def _acl_plain_binary(self, other, opname):
    """Use the native ACL binary for an already-compatible dense pair."""
    if (not getattr(_owner.jt.compiler, "has_acl", False)
            or not _plain_dense_fast_tensor(self)
            or not _plain_dense_fast_tensor(other)
            or getattr(self, "placement_backend", 0) != 2
            or getattr(other, "placement_backend", 0) != 2
            or _autocast_state.order
            or _jittor_dtype_name(self.dtype) != _jittor_dtype_name(other.dtype)):
        return None
    return _binary_native(opname, self, other)


def _acl_plain_scalar_mul(self, other):
    if (type(other) not in (int, float)
            or not getattr(_owner.jt.compiler, "has_acl", False)
            or not _plain_dense_fast_tensor(self)
            or getattr(self, "placement_backend", 0) != 2
            or _autocast_state.order
            or _jittor_dtype_name(self.dtype) != "float32"):
        return None
    return _binary_native("__mul__", self, other)


def _tensor_add(self, other):
    if _active_threads:
        handled, result = _mode_binary("add", self, other)
        if handled:
            return result
    if getattr(type(other), "_is_dtensor_class", False):
        return NotImplemented
    fast_acl = _acl_plain_binary(self, other, "__add__")
    if fast_acl is not None:
        return fast_acl
    host_tag_pair = bool(_JT_HOST_TAGS) and (id(self) in _JT_HOST_TAGS or id(other) in _JT_HOST_TAGS)
    if host_tag_pair and not getattr(self, "_is_meta", False) and not getattr(other, "_is_meta", False):
        cached = _try_host_scalar_binary("add", self, other)
        if cached is not None:
            return cached
    rope_sin = getattr(other, "_jt_rope_sin", None)
    if rope_sin is not None:
        fused = _try_rope_add(self, other, self, other, rope_sin)
        if fused is not None:
            return fused
    rope_sin = getattr(self, "_jt_rope_sin", None)
    if rope_sin is not None:
        fused = _try_rope_add(self, other, other, self, rope_sin)
        if fused is not None:
            return fused
    mod_ln = getattr(self, "_jt_mod_ln_mul", None)
    if mod_ln is not None:
        if getattr(self, "__dict__", {}).get("_jt_nhwc_norm_mul") is not None:
            from jittor.backends.cuda.kernels.nn.nhwc_channel_norm_cuda import (
                try_nhwc_channel_norm_affine_add_cuda,
            )
            fused = try_nhwc_channel_norm_affine_add_cuda(self, other)
            if fused is not None:
                return _owner._mark_cpu_like(fused, self)
        fused = _try_fused_mod_ln_add(mod_ln, other)
        if fused is not None:
            return fused
    mod_ln = getattr(other, "_jt_mod_ln_mul", None)
    if mod_ln is not None:
        if getattr(other, "__dict__", {}).get("_jt_nhwc_norm_mul") is not None:
            from jittor.backends.cuda.kernels.nn.nhwc_channel_norm_cuda import (
                try_nhwc_channel_norm_affine_add_cuda,
            )
            fused = try_nhwc_channel_norm_affine_add_cuda(other, self)
            if fused is not None:
                return _owner._mark_cpu_like(fused, other)
        fused = _try_fused_mod_ln_add(mod_ln, self)
        if fused is not None:
            return fused
    fast = _FAST_BINARY
    if fast is not None:
        if _autocast_state.order:
            fast = _owner.jt.core._autocast_tensor_binary
        out = fast(self, other, 0)
        if out is not None:
            if host_tag_pair:
                _tag_lazy_host_expr(out, "add", self, other)
            return _tag_one_plus(self, other, out)
    out = _promoting_binary(self, other, '__add__', False)
    if host_tag_pair:
        _tag_lazy_host_expr(out, "add", self, other)
    return _tag_one_plus(self, other, out)


def _tensor_radd(self, other):
    if _active_threads:
        handled, result = _mode_binary("add", other, self)
        if handled:
            return result
    host_tag_pair = bool(_JT_HOST_TAGS) and (id(self) in _JT_HOST_TAGS or id(other) in _JT_HOST_TAGS)
    if host_tag_pair and not getattr(self, "_is_meta", False) and not getattr(other, "_is_meta", False):
        cached = _try_host_scalar_binary("add", other, self)
        if cached is not None:
            return cached
    rope_sin = getattr(self, "_jt_rope_sin", None)
    if rope_sin is not None:
        fused = _try_rope_add(self, other, other, self, rope_sin, reflected=True)
        if fused is not None:
            return fused
    rope_sin = getattr(other, "_jt_rope_sin", None)
    if rope_sin is not None:
        fused = _try_rope_add(self, other, self, other, rope_sin, reflected=True)
        if fused is not None:
            return fused
    mod_ln = getattr(self, "_jt_mod_ln_mul", None)
    if mod_ln is not None:
        if getattr(self, "__dict__", {}).get("_jt_nhwc_norm_mul") is not None:
            from jittor.backends.cuda.kernels.nn.nhwc_channel_norm_cuda import (
                try_nhwc_channel_norm_affine_add_cuda,
            )
            fused = try_nhwc_channel_norm_affine_add_cuda(self, other)
            if fused is not None:
                return _owner._mark_cpu_like(fused, self)
        fused = _try_fused_mod_ln_add(mod_ln, other)
        if fused is not None:
            return fused
    mod_ln = getattr(other, "_jt_mod_ln_mul", None)
    if mod_ln is not None:
        if getattr(other, "__dict__", {}).get("_jt_nhwc_norm_mul") is not None:
            from jittor.backends.cuda.kernels.nn.nhwc_channel_norm_cuda import (
                try_nhwc_channel_norm_affine_add_cuda,
            )
            fused = try_nhwc_channel_norm_affine_add_cuda(other, self)
            if fused is not None:
                return _owner._mark_cpu_like(fused, other)
        fused = _try_fused_mod_ln_add(mod_ln, self)
        if fused is not None:
            return fused
    fast = _FAST_BINARY
    if fast is not None:
        if _autocast_state.order:
            fast = _owner.jt.core._autocast_tensor_binary
        out = fast(self, other, 1)
        if out is not None:
            if host_tag_pair:
                _tag_lazy_host_expr(out, "add", other, self)
            return _tag_one_plus(self, other, out)
    out = _promoting_binary(self, other, '__radd__', True)
    if host_tag_pair:
        _tag_lazy_host_expr(out, "add", other, self)
    return _tag_one_plus(self, other, out)


def _tensor_sub(self, other):
    if _active_threads:
        handled, result = _mode_binary("sub", self, other)
        if handled:
            return result
    fast_acl = _acl_plain_binary(self, other, "__sub__")
    if fast_acl is not None:
        return fast_acl
    fast = _FAST_BINARY
    if fast is not None:
        if _autocast_state.order:
            fast = _owner.jt.core._autocast_tensor_binary
        out = fast(self, other, 2)
        if out is not None:
            return out
    return _promoting_binary(self, other, '__sub__', False)


def _tensor_rsub(self, other):
    if _active_threads:
        handled, result = _mode_binary("sub", other, self)
        if handled:
            return result
    fast = _FAST_BINARY
    if fast is not None:
        if _autocast_state.order:
            fast = _owner.jt.core._autocast_tensor_binary
        out = fast(self, other, 3)
        if out is not None:
            return out
    return _promoting_binary(self, other, '__rsub__', True)


def _cuda_scalar_multiply(self, other):
    """Torch CUDA half scalar opmath, without changing native arithmetic.

    A Python number keeps the Tensor's result dtype, but the CUDA coefficient
    is FP32. Native mixed-half codegen otherwise narrows that coefficient
    before multiplying, changing both the output and its input derivative.
    """
    if self.placement_backend == 0:
        return None
    if type(other) is int:
        if not -(1 << 63) <= other < (1 << 64):
            return None
        other = float(other)
    if not self.__dict__:
        product = _owner.jt.core._cuda_half_scalar_product(self, other)
        if product is not None:
            return product
    context = get_install_context(_owner.jt)
    native_api = context.state["tensor_native_api"]
    own = _own_dtype_name(self, native_api)
    if own not in ("float16", "bfloat16") or _device(self).type != "cuda":
        return None
    from ...frontend import tensor_frontend
    with tensor_frontend(context.state["Var"], like=self), _owner.jt.flag_scope(amp_reg=0):
        wide = self.cast("float32")
        result = native_api["operators"]["__mul__"](wide, other).cast(own)
    return _owner._mark_cpu_like(result, self)


def _tag_rope_sin_mul(left, right, out):
    if (getattr(left, "_jt_rotate_half_src", None) is not None
            or getattr(right, "_jt_rotate_half_src", None) is not None):
        from . import _canonical_concat_unoverridden
        _owner.jt.core._try_tag_rope_sin_mul(left, right, out, _canonical_concat_unoverridden)
    plain_ln = getattr(left, "_jt_plain_ln", None)
    if (isinstance(plain_ln, tuple) and len(plain_ln) >= 2
            and isinstance(right, _owner.jt.Var)):
        out._jt_mod_ln_mul = (plain_ln[0], plain_ln[1], right, left)
    elif isinstance(right, _owner.jt.Var):
        plain_ln = getattr(right, "_jt_plain_ln", None)
        if isinstance(plain_ln, tuple) and len(plain_ln) >= 2:
            out._jt_mod_ln_mul = (plain_ln[0], plain_ln[1], left, right)
    rotated = getattr(left, "_jt_interleaved_rope", None)
    if rotated is not None:
        return interleaved_rope.tag_product(left, right, out, rotated)
    rotated = getattr(right, "_jt_interleaved_rope", None)
    if rotated is not None:
        return interleaved_rope.tag_product(right, left, out, rotated)
    if (getattr(left, "__dict__", {}).get("_jt_nhwc_norm") is not None
            or getattr(right, "__dict__", {}).get("_jt_nhwc_norm") is not None):
        from jittor.backends.cuda.kernels.nn.nhwc_channel_norm_cuda import (
            tag_nhwc_norm_mul,
        )
        return tag_nhwc_norm_mul(left, right, out)
    return out


def _try_split_silu_mul(activated, value, tag):
    gate, gate_ptr, gate_version, activation_ptr, activation_version = tag
    if (not isinstance(value, _NativeVar) or _autocast_state.order
            or gate.var_ptr != gate_ptr or gate._saved_storage_version() != gate_version
            or activated.var_ptr != activation_ptr
            or activated._saved_storage_version() != activation_version):
        return None
    act_dict = activated.__dict__
    if (act_dict.get("_torch_hooks")
            or id(activated) in _owner.get_tensor_state(_owner.jt).retained):
        return None
    from jittor._runtime.dispatch import try_dispatch
    if gate.placement_backend == 1:
        from jittor.backends.cuda.kernels.nn import swiglu_cuda  # noqa: F401

    return try_dispatch("nn.silu_and_mul.split", gate, value)


def _split_silu_mul(left, right):
    tag = getattr(left, "_jt_silu_operand", None)
    if tag is not None:
        return _try_split_silu_mul(left, right, tag)
    tag = getattr(right, "_jt_silu_operand", None)
    if tag is not None:
        return _try_split_silu_mul(right, left, tag)
    return None


def _read_broadcast_add_slice(tensor, other):
    if (tensor.placement_backend != 1 or not isinstance(other, _NativeVar)
            or tensor.ndim != 3 or _jittor_dtype_name(tensor.dtype) != "float32"
            or tensor._storage_is_contiguous() or not _owner.jt.flags.no_grad
            or _owner.jt.flags.amp_reg):
        return tensor
    from jittor.ops.shape_ops import _pending_slice_of_float_add

    operands = _pending_slice_of_float_add(tensor)
    if operands is None:
        return tensor
    a, b = operands
    return a.float() + b.float()


def _try_gelu_mul(activated, value, offer):
    gate, gate_version, activation_version, dense_gate = offer
    if (not _owner.jt.flags.no_grad or _autocast_state.order
            or not isinstance(value, _NativeVar) or activated.is_finished
            or gate._saved_storage_version() != gate_version
            or activated._saved_storage_version() != activation_version):
        return None
    from jittor._runtime.dispatch import try_dispatch
    from jittor.backends.cuda.kernels.nn import swiglu_cuda  # noqa: F401

    return try_dispatch("nn.gelu_and_mul.inference", gate, value, dense_gate=dense_gate)


def _gelu_mul(left, right):
    offer = getattr(left, "_jt_gelu_operand", None)
    if offer is not None:
        return _try_gelu_mul(left, right, offer)
    offer = getattr(right, "_jt_gelu_operand", None)
    return None if offer is None else _try_gelu_mul(right, left, offer)


def _pointwise_sigmoid_mul(left, right):
    offer = getattr(right, "_jt_pointwise_sigmoid_mul", None)
    if offer is None:
        left, right = right, left
        offer = getattr(right, "_jt_pointwise_sigmoid_mul", None)
    if (offer is None or _autocast_state.order or right.is_finished
            or not isinstance(left, _NativeVar) or right._saved_storage_version() != offer[0]):
        return None
    return offer[1](left)


def _try_silu_mul(activated, value, offer):
    gate, gate_ptr, gate_ver, act_ptr, act_ver = offer
    if (not _owner.jt.flags.no_grad or _owner.jt.flags.amp_reg or _autocast_state.order
            or not isinstance(value, _NativeVar) or activated.is_finished
            or gate.var_ptr != gate_ptr or gate._saved_storage_version() != gate_ver
            or activated.var_ptr != act_ptr or activated._saved_storage_version() != act_ver
            or value.placement_backend != 1 or value.device_id != gate.device_id
            or value.dtype != gate.dtype or tuple(value.shape) != tuple(gate.shape)
            or not gate._storage_is_contiguous() or not value._storage_is_contiguous()):
        return None
    from jittor.backends.cuda.kernels.nn.silu_cuda import _swiglu_forward_cuda
    out = _swiglu_forward_cuda(gate, value).stop_grad()
    if _owner.jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import _remember_pure_code
        out = _remember_pure_code(out)
    return out


def _silu_mul(left, right):
    offer = getattr(left, "_jt_silu_operand", None)
    if offer is not None:
        return _try_silu_mul(left, right, offer)
    offer = getattr(right, "_jt_silu_operand", None)
    return None if offer is None else _try_silu_mul(right, left, offer)


def _tensor_mul(self, other):
    if _active_threads:
        handled, result = _mode_binary("mul", self, other)
        if handled:
            return result
    other_is_var = isinstance(other, _NativeVar)
    # The fusion offers and product tags below require two tensor operands.
    has_tags = other_is_var and (bool(self.__dict__) or bool(other.__dict__))
    if has_tags:
        gated = _split_silu_mul(self, other)
        if gated is not None:
            return gated
        gated = _silu_mul(self, other)
        if gated is not None:
            return gated
        gated = _gelu_mul(self, other)
        if gated is not None:
            return gated
        gated = _pointwise_sigmoid_mul(self, other)
        if gated is not None:
            return gated
    if type(other) in (int, float):
        scalar = _acl_plain_scalar_mul(self, other)
        if scalar is not None:
            return scalar
        scalar = _cuda_scalar_multiply(self, other)
        if scalar is not None:
            return scalar
    fast_acl = _acl_plain_binary(self, other, "__mul__")
    if fast_acl is not None:
        return fast_acl
    if type(other) in (int, float) and _preserve_autocast_arithmetic():
        with _owner.jt.flag_scope(amp_reg=0):
            return _promoting_binary(self, other, '__mul__', False)
    if other_is_var:
        if self.placement_backend == 1:
            self = _read_broadcast_add_slice(self, other)
        if other.placement_backend == 1:
            other = _read_broadcast_add_slice(other, self)
    fast = _FAST_BINARY
    if fast is not None:
        if _autocast_state.order:
            fast = _owner.jt.core._autocast_tensor_binary
        out = fast(self, other, 4)
        if out is not None:
            return _tag_rope_sin_mul(self, other, out) if has_tags else out
    out = _promoting_binary(self, other, '__mul__', False)
    return _tag_rope_sin_mul(self, other, out) if has_tags else out


def _tensor_rmul(self, other):
    if _active_threads:
        handled, result = _mode_binary("mul", other, self)
        if handled:
            return result
    other_is_var = isinstance(other, _NativeVar)
    has_tags = other_is_var and (bool(self.__dict__) or bool(other.__dict__))
    if has_tags:
        gated = _split_silu_mul(other, self)
        if gated is not None:
            return gated
        gated = _silu_mul(other, self)
        if gated is not None:
            return gated
        gated = _gelu_mul(other, self)
        if gated is not None:
            return gated
        gated = _pointwise_sigmoid_mul(other, self)
        if gated is not None:
            return gated
    if type(other) in (int, float):
        scalar = _cuda_scalar_multiply(self, other)
        if scalar is not None:
            return scalar
    if type(other) in (int, float) and _preserve_autocast_arithmetic():
        with _owner.jt.flag_scope(amp_reg=0):
            return _promoting_binary(self, other, '__rmul__', True)
    if other_is_var:
        if self.placement_backend == 1:
            self = _read_broadcast_add_slice(self, other)
        if other.placement_backend == 1:
            other = _read_broadcast_add_slice(other, self)
    fast = _FAST_BINARY
    if fast is not None:
        if _autocast_state.order:
            fast = _owner.jt.core._autocast_tensor_binary
        out = fast(self, other, 5)
        if out is not None:
            return _tag_rope_sin_mul(other, self, out) if has_tags else out
    out = _promoting_binary(self, other, '__rmul__', True)
    return _tag_rope_sin_mul(other, self, out) if has_tags else out


def _tensor_floordiv(self, other):
    return _promoting_binary(self, other, '__floordiv__', False)


def _tensor_rfloordiv(self, other):
    return _promoting_binary(self, other, '__rfloordiv__', True)


def _tensor_mod(self, other):
    fast = _FAST_BINARY
    if fast is not None and not _autocast_state.order:
        out = fast(self, other, 8)
        if out is not None:
            return out
    return _promoting_binary(self, other, '__mod__', False)


def _tensor_rmod(self, other):
    return _promoting_binary(self, other, '__rmod__', True)


class _ScalarCube(_owner.jt.Function):
    def _run_call(self, value):
        self.base = _owner.jt.ops.reshape(value, value.shape)
        return super()._run_call(value)

    def execute(self, value):
        return (value * value) * value

    def grad(self, upstream):
        # Torch differentiates scalar pow using the ordinary power rule,
        # independently of the rounded multiplications in the forward.
        return upstream * (3 * self.base.pow(2))


def _check_int_negative_pow_scalar(self, exponent):
    if (_jittor_dtype_name(self.dtype) in _INT_POW_RECEIVER_DTYPES
            and isinstance(exponent, _owner.numbers.Integral)
            and not isinstance(exponent, bool)
            and int(exponent) < 0):
        raise RuntimeError("Integers to negative integer powers are not allowed.")


def _tensor_pow(self, other):
    if _active_threads:
        handled, result = _mode_binary("pow", self, other)
        if handled:
            return result
    _check_int_negative_pow_scalar(self, other)
    is_square = (
        isinstance(other, (int, float, _owner.np.integer, _owner.np.floating))
        and not isinstance(other, bool)
        and other == 2
    )
    # For real floating tensors, x**2 and x*x have the same forward values and
    # the same autograd rule. Keep this shortcut in training graphs too. The
    # old guard restricted it to inference and made the common
    # ``loss = y.float().pow(2).mean()`` path launch the heavier generic power
    # operator on every training step.
    can_square_shortcut = _plain_dense_fast_tensor(self)
    if _preserve_autocast_arithmetic():
        self, other = _cuda_autocast_fp32_input(self), _cuda_autocast_fp32_input(other)
        with _owner.jt.flag_scope(amp_reg=0):
            if can_square_shortcut and is_square and _jittor_dtype_name(self.dtype) in ('float16', 'bfloat16', 'float32', 'float64'):
                return self * self
            return _promoting_binary(self, other, '__pow__', False)
    if can_square_shortcut and is_square and _jittor_dtype_name(self.dtype) in ('float16', 'bfloat16', 'float32', 'float64'):
        return self * self
    if isinstance(other, (int, float, _owner.np.integer, _owner.np.floating)) and other == 3:
        dtype = _jittor_dtype_name(self.dtype)
        if dtype in ('float16', 'bfloat16'):
            from jittor._runtime.dispatch import dispatch_context

            backend = dispatch_context(self).backend
            if backend == 'cuda' or (backend == 'cpu' and dtype == 'bfloat16'):
                # ATen's scalar-cube specialization rounds the square and
                # the final multiplication in the tensor's storage dtype.
                if _owner.jt.flags.no_grad or not self.requires_grad:
                    return (self * self) * self
                return _ScalarCube.apply(self)
    return _promoting_binary(self, other, '__pow__', False)


def _api_pow(self, exponent):
    return _tensor_pow(self, exponent)


def _tensor_rpow(self, other):
    if _preserve_autocast_arithmetic():
        self, other = _cuda_autocast_fp32_input(self), _cuda_autocast_fp32_input(other)
        with _owner.jt.flag_scope(amp_reg=0):
            return _promoting_binary(self, other, '__rpow__', True)
    return _promoting_binary(self, other, '__rpow__', True)


def _tensor_truediv(self, other):
    if _active_threads:
        handled, result = _mode_binary("div", self, other)
        if handled:
            return result
    if not _autocast_state.order:
        if (self.ndim == 4 and not self.is_finished
                and isinstance(other, _NativeVar) and other.ndim == 4
                and other.shape[1] == 1 and not other.is_finished):
            from jittor.backends.cuda.kernels.nn.nhwc_channel_norm_cuda import (
                try_nhwc_channel_norm_div_cuda,
            )
            fused = try_nhwc_channel_norm_div_cuda(self, other)
            if fused is not None:
                return _owner._mark_cpu_like(fused, self)
        fast = _FAST_BINARY
        if fast is not None:
            out = fast(self, other, 6)
            if out is not None:
                return out
    return _true_division(self, other, '__truediv__')


def _tensor_rtruediv(self, other):
    if _active_threads:
        handled, result = _mode_binary("div", other, self)
        if handled:
            return result
    fast = _FAST_BINARY
    if fast is not None and not _autocast_state.order:
        out = fast(self, other, 7)
        if out is not None:
            return out
    return _true_division(self, other, '__rtruediv__')


def _tensor_eq(self, other):
    # Python comparisons must allow the reflected operand's implementation,
    # including sentinel objects used in ordinary cache/control-flow checks.
    # The explicit Tensor.eq / torch.eq APIs retain their argument errors.
    if not _comparison_operand(other):
        return NotImplemented
    if _JT_HOST_TAGS and (id(self) in _JT_HOST_TAGS or id(other) in _JT_HOST_TAGS):
        cached = _try_host_scalar_binary(
            "eq", self, other,
            fallback_builder=lambda: _binary_native('__eq__', self, other),
        )
        if cached is not None:
            return cached
    return _binary_native('__eq__', self, other)


_BINARY_APIS = {
    '__eq__': _tensor_eq,
    '__add__': _tensor_add,
    '__radd__': _tensor_radd,
    '__sub__': _tensor_sub,
    '__rsub__': _tensor_rsub,
    '__mul__': _tensor_mul,
    'mul': _tensor_mul,
    'multiply': _tensor_mul,
    '__rmul__': _tensor_rmul,
    '__floordiv__': _tensor_floordiv,
    '__rfloordiv__': _tensor_rfloordiv,
    '__mod__': _tensor_mod,
    '__rmod__': _tensor_rmod,
    '__pow__': _tensor_pow,
    'pow': _api_pow,
    '__rpow__': _tensor_rpow,
    '__truediv__': _tensor_truediv,
    '__rtruediv__': _tensor_rtruediv,
}


def _fill_captured_state(self, val):
    """Fill state a step capture replays in its own buffer; True if done.

    `_ip` rebinds the tensor to a newly computed one. For state a capture
    keeps (`_capture_owned`), the capture still holds the old buffer, so the
    new one is a second copy for as long as the capture lives: a static KV
    cache reset before every `generate` held two caches through the prompt.
    A setitem over the whole tensor fills the old buffer in place instead.
    Only a constant fill without a gradient: one that read the tensor itself
    could read what it is overwriting.
    """
    if (not self._capture_owned() or not self.shape
            or not (_owner.jt.flags.no_grad or self.is_stop_grad())
            or getattr(self, "_torch_data_owner", None) is not None):
        return False
    value = _owner.jt.array(val).cast(self.dtype)
    self.assign(self.setitem((slice(None),) * len(self.shape), value))
    return True


from math import copysign as _copysign
from jittor._runtime.graph_replay import _capture_state as _replay_capture_state


def _in_replay_or_capture():
    jt = _owner.jt
    return (
        bool(getattr(_replay_capture_state, "stack", ()))
        or jt.core._state_capture_active()
        or jt.core.graph_capture_active()
    )


def _is_positive_zero_scalar(val):
    if val is False:
        return True
    t = type(val)
    if t is int:
        return val == 0
    if t is float:
        return val == 0.0 and _copysign(1.0, val) > 0.0
    return False


def _dispatch_inplace(op_name, overload, args, kwargs=None):
    from ...wrapper_subclass import dispatch_torch_dispatch
    aten = get_install_context(_owner.jt).target_namespace.ops.aten
    op = getattr(getattr(aten, op_name), overload)
    return dispatch_torch_dispatch(op, args, kwargs or {})


def _api_fill(self, val):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        ov = "Tensor" if isinstance(val, _NativeVar) else "Scalar"
        handled, result = _dispatch_inplace("fill_", ov, (self, val))
        if handled:
            return result
    if _fill_captured_state(self, val):
        return self
    jt = _owner.jt
    own_dtype = _jittor_dtype_name(self.dtype)
    if own_dtype == "bool":
        val = bool(val)
    if _maybe_overlapping_view(self):
        return _write_overlapping_view(self, val, fill=True)
    can_direct_cuda = (
        getattr(self, "_torch_data_owner", None) is None
        and not _in_replay_or_capture()
    )
    direct_bool = type(val) is bool and own_dtype == "bool" and can_direct_cuda
    if can_direct_cuda and not self.numel() and isinstance(val, (bool, int, float)):
        # The empty view has no bytes to change. The native self-copy still
        # advances the shared write version without constructing a source.
        self._copy_into(self, False)
        return self
    if direct_bool and (jt.flags.no_grad or not self.requires_grad) and self._try_fill_bool_cuda(val):
        return self
    if (can_direct_cuda and (jt.flags.no_grad or not self.requires_grad)
            and _is_positive_zero_scalar(val) and self._try_fill_zero_cuda()):
        return self
    with _new_scope(self, None):
        if direct_bool:
            value = jt.full(self.shape, val, self.dtype)
        else:
            value = jt.ones(self.shape, self.dtype).stop_grad() * val
            if _jittor_dtype_name(value.dtype) != own_dtype:
                value = value.cast(own_dtype)
    return _ip(self, value, preserve_storage=True)


def _api_fill_diagonal(self, fill_value, wrap=False):
    """Fill the shared diagonal in place on the tensor's own device."""
    shape = tuple(self.shape)
    if len(shape) < 2:
        raise RuntimeError("dimensions must be at least 2")
    if len(shape) > 2 and len(set(shape)) != 1:
        raise RuntimeError("all dimensions of input must be of equal length")

    from jittor._core.var import device_scope_like
    with device_scope_like(self):
        if len(shape) == 2 and wrap and shape[0] > shape[1] and shape[1]:
            columns = shape[1]
            step = columns + 1
            length = (shape[0] * columns + step - 1) // step
            linear = _owner.jt.arange(length, dtype="int64") * step
            indices = (linear // columns, linear % columns)
        else:
            length = min(shape)
            diagonal = _owner.jt.arange(length, dtype="int64")
            indices = (diagonal,) * len(shape)
        if length:
            self[indices] = fill_value
    return self


def _api_zero(self):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_inplace("zero_", "default", (self,))
        if handled:
            return result
    if _fill_captured_state(self, 0):
        return self
    if _maybe_overlapping_view(self):
        return _write_overlapping_view(self, 0, fill=True)
    jt = _owner.jt
    if (getattr(self, "_torch_data_owner", None) is None
            and (jt.flags.no_grad or not self.requires_grad)
            and not _in_replay_or_capture()
            and self._try_fill_zero_cuda()):
        return self
    with _new_scope(self, None), jt.no_grad():
        zeros = jt.zeros(self.shape, self.dtype)
    if self.requires_grad and not jt.flags.no_grad and not self.is_leaf:
        # Select rather than multiply by zero: NaN/Inf values must clear to
        # exact zero while the old non-leaf graph receives a zero derivative.
        zeros = jt.ternary(zeros.cast("bool"), _inplace_view_input(self), zeros)
    return _ip(self, zeros, preserve_storage=True)


def _api_zero_batch(tensors):
    """``Tensor.zero_`` for a list, through one reader sync.

    ``_copy_detached_storage`` resolves every pending reader of a tensor's
    storage before it writes -- that is what keeps a detached alias correct --
    and doing it once per tensor also drained the device between writes.
    ``Module.zero_grad(set_to_none=False)`` paid that 199 times for BERT-large
    and cost 12 ms against PyTorch's 1.5 ms. Nothing in this list reads a
    parameter, so one sweep ahead of the writes covers all of them; anything
    the single-tensor path must handle itself (a deferred capture, an unbuilt
    tensor, a differentiable one) falls back to it.
    """
    if not tensors:
        return
    _owner.jt.sync_all()
    cache = {}
    for tensor in tensors:
        if (getattr(tensor, "_mem_ptr_now", None) is None
                or (tensor.requires_grad and not _owner.jt.flags.no_grad
                    and not tensor.is_leaf)
                or _fill_captured_state(tensor, 0)):
            tensor.zero_()
            continue
        key = (tuple(tensor.shape), str(tensor.dtype))
        zeros = cache.get(key)
        if zeros is None:
            with _new_scope(tensor, None), _owner.jt.no_grad():
                zeros = _owner.jt.zeros(tensor.shape, tensor.dtype)
            cache[key] = zeros
        with _owner.jt.no_grad():
            if not tensor._copy_view_into(zeros):
                tensor._copy_into(zeros)


def _write_inplace_arithmetic_result(self, value, *, fresh_result=False, addend=None):
    if tuple(value.shape) != tuple(self.shape):
        raise RuntimeError("in-place result shape does not match destination shape")
    result_dtype, target_dtype = value.dtype, self.dtype
    if result_dtype != target_dtype:
        namespace = get_install_context(_owner.jt).target_namespace
        if not namespace.can_cast(result_dtype, target_dtype):
            raise RuntimeError("result type can't be cast to the destination type")
        value = value.cast(_jittor_dtype_name(target_dtype))
    if addend is not None and _maybe_overlapping_view(self):
        # CPU visits repeated destinations in order. CUDA updates aliases
        # from the same pre-write values.
        if not self.is_cuda and _jittor_dtype_name(self.dtype) != "bool":
            return _write_overlapping_view(self, addend, accumulate=True)
        return _write_overlapping_view(self, value)
    return _ip(self, value, preserve_storage=True, fresh_result=fresh_result)


def _inplace_add_sub(self, other, alpha, subtract=False):
    if (not subtract and _CUDA_FAST_INPLACE_ADD is not None
            and isinstance(other, _NativeVar)
            and isinstance(alpha, (int, float)) and not isinstance(alpha, bool)
            and not getattr(_GRAPH_REPLAY_STATE, "stack", ())
            and _CUDA_FAST_INPLACE_ADD(self, other, float(alpha))):
        return self
    other = _dense_arithmetic_operand(other)
    if subtract and (
            _jittor_dtype_name(self.dtype) == "bool"
            or isinstance(other, bool)
            or (isinstance(other, _NativeVar)
                and _jittor_dtype_name(other.dtype) == "bool")):
        if type(alpha) is int and not -(1 << 63) <= alpha < (1 << 64):
            raise OverflowError("alpha is outside the integer scalar range")
        self._check_inplace_autograd()
        raise RuntimeError("Subtraction with bool tensors is not supported")
    src = _inplace_view_input(self)
    if type(alpha) is int and alpha == 1:
        # The default does not need a scale operator or an intermediate
        # tensor. In particular, multiplying a bool RHS by 1 promotes it.
        scaled_other = other
        value = src - other if subtract else src + other
    elif (not subtract and type(alpha) in (int, bool)
            and _jittor_dtype_name(self.dtype) == "bool"
            and (isinstance(other, bool)
                 or (isinstance(other, _NativeVar)
                     and _jittor_dtype_name(other.dtype) == "bool"))):
        # Boolean alpha is logical, after the scalar integer-range check.
        if not -(1 << 63) <= alpha < (1 << 64):
            raise OverflowError("alpha is outside the integer scalar range")
        scaled_other = other if alpha else False
        value = src + scaled_other
    else:
        left, scaled_other = _scaled_add_operands(src, other, alpha, inplace=True)
        value = left - scaled_other if subtract else left + scaled_other
    return _write_inplace_arithmetic_result(
        self, value, fresh_result=True, addend=None if subtract else scaled_other)


def _api_add(self, o, alpha=1):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        kw = {"alpha": alpha} if alpha != 1 else {}
        handled, result = _dispatch_inplace("add_", "Tensor", (self, o), kw)
        if handled:
            return result
    return _inplace_add_sub(self, o, alpha)


def _api_sub(self, o, alpha=1):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        kw = {"alpha": alpha} if alpha != 1 else {}
        handled, result = _dispatch_inplace("sub_", "Tensor", (self, o), kw)
        if handled:
            return result
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_sub, o, alpha)
    return _inplace_add_sub(self, o, alpha, subtract=True)


def _inplace_saved_input(self, other):
    # Multiplication/division backward needs the pre-write destination when
    # differentiating the RHS. Save independent storage before its version
    # changes, just as an eager in-place operator saves its old input.
    src = _inplace_view_input(self)
    if (not _owner.jt.flags.no_grad and isinstance(other, _NativeVar)
            and other.requires_grad):
        return src.clone()
    return src


def _api_mul(self, o):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_inplace("mul_", "Tensor", (self, o))
        if handled:
            return result
    if (_CUDA_FAST_INPLACE_MUL_SCALAR is not None
            and not isinstance(o, bool)
            and (isinstance(o, (int, float))
                 or (isinstance(o, _NativeVar) and o.numel() == 1))
            and not getattr(_GRAPH_REPLAY_STATE, "stack", ())
            and _CUDA_FAST_INPLACE_MUL_SCALAR(self, o)):
        return self
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_mul, o)
    value = _inplace_saved_input(self, o) * o
    return _write_inplace_arithmetic_result(self, value, fresh_result=True)


def _api_div(self, o):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_inplace("div_", "Tensor", (self, o))
        if handled:
            return result
    if (_CUDA_FAST_INPLACE_DIV_SCALAR is not None
            and isinstance(o, (int, float)) and not isinstance(o, bool)
            and not getattr(_GRAPH_REPLAY_STATE, "stack", ())
            and _CUDA_FAST_INPLACE_DIV_SCALAR(self, o)):
        return self
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_div, o)
    value = _inplace_saved_input(self, o) / o
    return _write_inplace_arithmetic_result(self, value, fresh_result=True)


def _api_pow_(self, exponent):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_pow_, exponent)
    self._check_inplace_autograd()
    _check_int_negative_pow_scalar(self, exponent)
    src = _inplace_view_input(self)
    if (not _owner.jt.flags.no_grad
            and (self.requires_grad
                 or (isinstance(exponent, _NativeVar) and exponent.requires_grad))):
        # pow backward reads the pre-write base tensor; snapshot independent
        # storage for the receiver while keeping exponent's version checks.
        src = src.clone()
    value = src.pow(exponent)
    return _write_inplace_arithmetic_result(self, value, fresh_result=True)


def _lerp_inplace_eager(self, end, weight):
    """Non-dispatching eager implementation for aten.lerp_.* kernels."""
    from ..numerical.elementwise import _compute_lerp_validated, _validate_lerp_args
    info = _validate_lerp_args(self, end, weight, inplace=True)
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _lerp_ordered, end, weight)
    from ..core import _check_elementwise_overlap
    _check_elementwise_overlap(self, end, None, dense_only=True)
    if isinstance(weight, _NativeVar):
        _check_elementwise_overlap(self, weight, None, dense_only=True)
    source = _inplace_view_input(self)
    if (not _owner.jt.flags.no_grad
            and (self.requires_grad
                 or end.requires_grad
                 or (isinstance(weight, _NativeVar) and weight.requires_grad))):
        source = source.clone()
    res = _compute_lerp_validated(source, end, weight, info, inplace=True)
    return _ip(self, res)


def _api_lerp(self, end, weight):
    from ..._tf_fast import _PLAIN_ARG_TYPES, get_plain_arg_types
    plain = _PLAIN_ARG_TYPES or get_plain_arg_types()
    need_tf = type(self) not in plain or type(end) not in plain or type(weight) not in plain
    if need_tf:
        from ...wrapper_subclass import dispatch_torch_function
        handled, res = dispatch_torch_function(
            _owner.compatibility_owner(_owner.jt).Tensor.lerp, (self, end, weight), {}
        )
        if handled:
            return res
    from ..numerical.elementwise import _check_lerp_arg_types, _lerp_eager
    _check_lerp_arg_types(self, end, weight, out=None, inplace=False)
    if _active_threads or need_tf:
        from ...wrapper_subclass import dispatch_torch_dispatch
        handled, res = dispatch_torch_dispatch("lerp", (self, end, weight), {})
        if handled:
            return res
    return _lerp_eager(self, end, weight, out=None)


def _api_lerp_(self, end, weight):
    from ..._tf_fast import _PLAIN_ARG_TYPES, get_plain_arg_types
    plain = _PLAIN_ARG_TYPES or get_plain_arg_types()
    need_tf = type(self) not in plain or type(end) not in plain or type(weight) not in plain
    if need_tf:
        from ...wrapper_subclass import dispatch_torch_function
        handled, res = dispatch_torch_function(
            _owner.compatibility_owner(_owner.jt).Tensor.lerp_, (self, end, weight), {}
        )
        if handled:
            return res
    from ..numerical.elementwise import _check_lerp_arg_types
    _check_lerp_arg_types(self, end, weight, out=None, inplace=True)
    if _active_threads or need_tf:
        ov = "Tensor" if isinstance(weight, _NativeVar) else "Scalar"
        handled, result = _dispatch_inplace("lerp_", ov, (self, end, weight))
        if handled:
            return result
    return _lerp_inplace_eager(self, end, weight)


def _unpack_addc_args(op_name, args, value, kwargs):
    if len(args) == 3:
        value, tensor1, tensor2 = args
    elif len(args) == 2:
        tensor1, tensor2 = args
    elif len(args) == 1 and "tensor2" in kwargs:
        tensor1 = args[0]
        tensor2 = kwargs.pop("tensor2")
    elif len(args) == 0 and "tensor1" in kwargs and "tensor2" in kwargs:
        tensor1 = kwargs.pop("tensor1")
        tensor2 = kwargs.pop("tensor2")
    else:
        raise TypeError(
            "%s() expected (tensor1, tensor2, *, value=1) or (value, tensor1, tensor2)"
            % op_name
        )
    if kwargs:
        raise TypeError(
            "%s() got unexpected keyword arguments: %s" % (op_name, ", ".join(sorted(kwargs)))
        )
    return tensor1, tensor2, value


def _api_addcmul_(self, *args, value=1, **kwargs):
    tensor1, tensor2, value = _unpack_addc_args("addcmul_", args, value, kwargs)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        kw = {"value": value} if value != 1 else {}
        handled, result = _dispatch_inplace("addcmul_", "default", (self, tensor1, tensor2), kw)
        if handled:
            return result
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _addcmul_ordered, tensor1, tensor2, value)
    return _ip(
        self, _inplace_view_input(self) + value * (tensor1 * tensor2), preserve_storage=True
    )


def _api_addcdiv_(self, *args, value=1, **kwargs):
    tensor1, tensor2, value = _unpack_addc_args("addcdiv_", args, value, kwargs)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        kw = {"value": value} if value != 1 else {}
        handled, result = _dispatch_inplace("addcdiv_", "default", (self, tensor1, tensor2), kw)
        if handled:
            return result
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _addcdiv_ordered, tensor1, tensor2, value)
    return _ip(
        self, _inplace_view_input(self) + value * (tensor1 / tensor2), preserve_storage=True
    )


def _api_cumsum_(self, dim, *, dtype=None):
    res = _owner.cumsum(_inplace_view_input(self), dim, dtype=dtype)
    return _ip(self, res, preserve_storage=True)


def _api_clamp_min(input, min, *, out=None):
    from .clamp_api import clamp_min_functional
    return clamp_min_functional(input, min, out=out, public_fn=_api_clamp_min)


_api_clamp_min.__name__ = "clamp_min"


def _api_clamp_max(input, max, *, out=None):
    from .clamp_api import clamp_max_functional
    return clamp_max_functional(input, max, out=out, public_fn=_api_clamp_max)


_api_clamp_max.__name__ = "clamp_max"


def _api_clamp_min_(self, min):
    from .clamp_api import clamp_min_inplace_method
    return clamp_min_inplace_method(self, min)


def _api_clamp_max_(self, max):
    from .clamp_api import clamp_max_inplace_method
    return clamp_max_inplace_method(self, max)


def _api_clamp(self, min=None, max=None, min_v=None, max_v=None):
    from .clamp_api import clamp_method
    return clamp_method(self, min=min, max=max, min_v=min_v, max_v=max_v)


def _api_clamp_alias(self, min=None, max=None, min_v=None, max_v=None):
    from .clamp_api import clamp_inplace_method
    return clamp_inplace_method(self, min=min, max=max, min_v=min_v, max_v=max_v)


def _api_torch_clamp_(input, min=None, max=None, min_v=None, max_v=None):
    from .clamp_api import _has_non_plain_clamp, clamp_inplace_method
    lo = min if min is not None else min_v
    hi = max if max is not None else max_v
    if _has_non_plain_clamp(input, lo, hi):
        from ...wrapper_subclass import dispatch_torch_function
        handled, res = dispatch_torch_function(_api_torch_clamp_, (input, lo, hi), {})
        if handled:
            return res
    return clamp_inplace_method(input, min=min, max=max, min_v=min_v, max_v=max_v)


_api_torch_clamp_.__name__ = "clamp_"


def _api_ne(self, other):
    return _torch_ne(self, other)


def _api_ne_alias(self, other):
    if not _comparison_operand(other):
        return NotImplemented
    return _torch_ne(self, other)


def _api_nonzero(input, as_tuple=False, *, out=None):
    if out is None:
        return _nonzero(input, as_tuple=as_tuple)
    if as_tuple:
        raise RuntimeError("nonzero does not support the out kwarg when as_tuple is True")
    from ..core import _write_tensor_out
    return _write_tensor_out(out, _nonzero(input), "nonzero", exact_dtype=True)


def _random_inplace(self, draw, *parameters, generator=None):
    tracks_grad = bool(self.requires_grad and not _owner.jt.flags.no_grad)
    # Validate before the sampler can reserve or advance a private/global RNG.
    if tracks_grad:
        if self.is_leaf:
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        if self._view_base_is_trainable_leaf():
            raise RuntimeError("a view of a leaf Variable that requires grad is being used in an in-place operation.")
    value = draw(self, *parameters, generator=generator)
    if tracks_grad:
        # Overwriting a non-leaf has a zero derivative through its old graph.
        # As in zero_(), selection clears even NaN/Inf without multiplying by 0.
        with _new_scope(self, None), _owner.jt.no_grad():
            mask = _owner.jt.zeros(self.shape, "bool")
        value = _owner.jt.ternary(mask, _inplace_view_input(self), value)
    return _ip(self, value, preserve_storage=True)


def _api_normal(self, mean=0.0, std=1.0, generator=None):
    from ..nn_init import _normal_values
    return _random_inplace(self, _normal_values, mean, std, generator=generator)


_VMAP_RANDOMNESS = None


def _bernoulli_values(tensor, p=0.5, generator=None, *, _raw_ok=False):
    """Adapt Bernoulli probabilities to the existing device RNG and writer."""
    global _VMAP_RANDOMNESS
    dtype = _jittor_dtype_name(tensor.dtype)
    floating = ("float16", "bfloat16", "float32", "float64")
    if dtype.startswith("complex"):
        raise RuntimeError("bernoulli_ requires a real or integral tensor")
    probability_tensor = isinstance(p, _NativeVar)
    if probability_tensor:
        probability_dtype = _jittor_dtype_name(p.dtype)
        if probability_dtype not in floating:
            raise RuntimeError("bernoulli_ probability tensor must have a floating dtype")
        if p.device != tensor.device:
            raise RuntimeError("bernoulli_ probability and output must use the same device")
        compute_dtype = "float64" if probability_dtype == "float64" else "float32"
    else:
        if not isinstance(p, _owner.numbers.Real):
            raise TypeError("bernoulli_ expects a probability number or Tensor")
        p = float(p)
        if not 0.0 <= p <= 1.0:
            raise RuntimeError("bernoulli_ expects p to be in [0, 1], but got p=%s" % p)
        compute_dtype = "float64" if dtype == "float64" else "float32"
    if (_raw_ok and generator is None and not probability_tensor
            and not getattr(tensor, "_is_meta", False)
            and not any_torch_dispatch_mode_on_stack()
            and (tensor.placement_backend >= 0
                 or (not _owner._var_is_cpu_resident(tensor)
                     and _owner.jt.core._current_tensor_placement() is None))):
        if _VMAP_RANDOMNESS is None:
            from ..numerical.batching import current_vmap_randomness as _VMAP_RANDOMNESS
        if _VMAP_RANDOMNESS() == "error":
            raise RuntimeError(
                "vmap: called random operation while in randomness error mode. "
                "Please use the 'randomness' argument to vmap to specify a randomness "
                "mode ('same' or 'different')."
            )
        with _device_scope_like(tensor, prefer_reference=True), _owner.jt.no_grad():
            uniform = _owner.jt.random(tuple(tensor.shape), compute_dtype, "uniform")
            value = (uniform <= 1 if p == 1.0 else uniform < p)
            if dtype != "bool":
                value = value.cast(dtype)
        return value
    target = get_install_context(_owner.jt).target_namespace
    with _device_scope_like(tensor, prefer_reference=True), _owner.jt.no_grad():
        if generator is not None:
            from ..factories import _native_generator
            native = _native_generator(generator)
            if native is not None and str(native.device).split(":", 1)[0] == "acl":
                raise NotImplementedError("ACL private Generator supports float32 uniform draws only")
        probabilities = p.broadcast(tensor.shape) if probability_tensor else p
        if probability_tensor and bool(((probabilities < 0) | (probabilities > 1) | _owner.jt.isnan(probabilities)).any().item()):
            raise RuntimeError("bernoulli_ expects p to be in [0, 1]")
        uniform = target.rand(tuple(tensor.shape), dtype=getattr(target, compute_dtype), device=tensor.device, generator=generator)
        value = (((uniform < probabilities) | (probabilities == 1)) if probability_tensor else (uniform <= 1 if p == 1 else uniform < p)).cast(dtype)
    if probability_tensor and dtype in floating and p.requires_grad and not _owner.jt.flags.no_grad:
        with _device_scope_like(tensor, prefer_reference=True), _owner.jt.no_grad():
            mask = _owner.jt.zeros(tensor.shape, "bool")
        value = _owner.jt.ternary(mask, p.broadcast(tensor.shape), value).cast(dtype)
    return value

_BERNOULLI_UNSET = object()

def _bernoulli_values_raw(tensor, p=0.5, generator=None):
    return _bernoulli_values(tensor, p, generator=generator, _raw_ok=True)

def _api_bernoulli(self, p=0.5, *, generator=None):
    return _random_inplace(self, _bernoulli_values_raw, p, generator=generator)

def _api_bernoulli_out(self, p=_BERNOULLI_UNSET, *, generator=None):
    if p is _BERNOULLI_UNSET:
        return _bernoulli_values(self, self, generator=generator)
    if isinstance(p, _NativeVar):
        if p.ndim != 0 or p.requires_grad: raise TypeError("bernoulli() expects a scalar probability")
        p = p.item()
    elif not isinstance(p, _owner.numbers.Real):
        raise TypeError("bernoulli() expects a scalar probability")
    return _bernoulli_values(self, p, generator=generator)


def _api_to_dense(self, dtype=None, *, masked_grad=None):
    if dtype is not None:
        return self.to(dtype=dtype)
    return self


def _api_to_sparse(self, sparse_dim=None, *, layout=None, blocksize=None, dense_dim=None):
    del blocksize
    target = get_install_context(_owner.jt).target_namespace
    if layout is not None:
        if layout == target.sparse_csr:
            return _api_to_sparse_csr(self, dense_dim=dense_dim)
        if layout != target.sparse_coo:
            raise NotImplementedError(f"to_sparse does not support layout={layout}")
    from ..numerical.sparse import sparse_coo_tensor
    from jittor._core.var import device_scope_like
    ndim = self.ndim
    sdim = ndim if sparse_dim is None else int(sparse_dim)
    if sdim < 0 or sdim > ndim:
        raise RuntimeError(f"sparse_dim must be in [0, {ndim}], got {sdim}")
    dev = self.device
    shp = tuple(int(s) for s in self.shape)
    tail_shape = list(shp[sdim:])
    with device_scope_like(self, prefer_reference=True), _owner.tensor_frontend(target.Tensor, device=dev):
        nz = self != 0
        for ax in range(ndim - 1, sdim - 1, -1):
            nz = nz.any(dim=ax)
        if sdim == 0:
            has_nz = bool(nz.item()) if int(self.numel()) > 0 else False
            if has_nz:
                idx = _owner.jt.empty((0, 1), dtype="int64")
                vals = self.reshape([1] + tail_shape).clone()
            else:
                idx = _owner.jt.empty((0, 0), dtype="int64")
                vals = _owner.jt.empty([0] + tail_shape, dtype=_jittor_dtype_name(self.dtype))
        else:
            coords = _owner.jt.where(nz)
            if not isinstance(coords, tuple):
                coords = (coords,)
            nnz = int(coords[0].shape[0]) if len(coords) > 0 else 0
            if nnz == 0:
                idx = _owner.jt.empty((sdim, 0), dtype="int64")
                vals = _owner.jt.empty([0] + tail_shape, dtype=_jittor_dtype_name(self.dtype))
            else:
                idx = _owner.jt.stack([c.int64() for c in coords], dim=0)
                vals = self[coords]
        return sparse_coo_tensor(
            idx, vals, size=shp, dtype=self.dtype, device=dev,
            is_coalesced=True, check_invariants=False,
        )


def _api_to_sparse_csr(self, dense_dim=None):
    if self.ndim < 2:
        raise RuntimeError(f"to_sparse_csr expects at least a 2D tensor, got {self.ndim}D")
    ddim = 0 if dense_dim is None else int(dense_dim)
    if self.ndim == 2 and ddim == 0:
        return _api_to_sparse(self, sparse_dim=2).to_sparse_csr()
    raise NotImplementedError("to_sparse_csr currently supports 2-D dense tensors with dense_dim=0")


def _api_is_inference(self):
    return bool(self._is_inference() or getattr(self, "_jittor_is_inference", False))


def _api_array_wrap(self, array, context=None):
    target = get_install_context(_owner.jt).target_namespace
    arr = _owner.np.asarray(array)
    if arr.dtype == _owner.np.bool_:
        arr = arr.astype(_owner.np.uint8)
    return target.from_numpy(arr.copy() if not arr.flags["C_CONTIGUOUS"] else arr)


def _api_reversed(self):
    if self.ndim == 0:
        raise TypeError("iteration over a 0-d tensor")
    return _owner.jt.flip(self, 0)


def _random_integer_values(tensor, low=None, high=None, generator=None):
    """Draw Torch random_ integers on the destination tensor's device."""
    dtype = _jittor_dtype_name(tensor.dtype)
    from jittor._core.var import device_scope_like
    from ..factories import _native_generator
    with device_scope_like(tensor), _owner.jt.no_grad():
        generator = _native_generator(generator)
        if high is not None:
            return _owner.jt.randint(
                low, high, tensor.shape, "int64", generator=generator
            ).cast(dtype)
        bits = {"bool": 1, "uint8": 8, "int8": 7, "int16": 15,
                "int32": 31, "int64": 63, "float16": 11,
                "bfloat16": 8, "float32": 24, "float64": 53}.get(dtype)
        if bits is None:
            raise TypeError("torch.Tensor.random_ requires a real or integral tensor")
        # Keep each piece exactly representable in the native random sampler.
        remaining = bits
        value = None
        while remaining:
            width = min(remaining, 21)
            piece = _owner.jt.randint(
                0, 1 << width, tensor.shape, "int64", generator=generator
            )
            value = piece if value is None else value * (1 << width) + piece
            remaining -= width
        return value.cast(dtype)


def _api_random(self, *args, generator=None, **kwargs):
    """Fill with integers using Torch's random_(to) / random_(from, to) forms."""
    unexpected = set(kwargs) - {"from", "to"}
    if unexpected:
        name = sorted(unexpected)[0]
        raise TypeError(f"random_() got an unexpected keyword argument '{name}'")
    if len(args) > 2:
        raise TypeError(f"random_() takes from 0 to 2 positional arguments but {len(args)} were given")
    if args and ("from" in kwargs or "to" in kwargs):
        raise TypeError("random_() received both positional and keyword bounds")
    if len(args) == 1:
        bounds = (0, int(args[0]))
    elif len(args) == 2:
        bounds = (int(args[0]), int(args[1]))
    elif "to" in kwargs:
        bounds = (int(kwargs.get("from", 0)), int(kwargs["to"]))
    elif "from" in kwargs:
        raise TypeError("random_() missing required argument 'to'")
    else:
        bounds = (None, None)
    if bounds[1] is not None and bounds[0] >= bounds[1]:
        raise RuntimeError(
            "random_ expects 'from' to be less than 'to', "
            f"but got from={bounds[0]} >= to={bounds[1]}"
        )
    return _random_inplace(
        self, _random_integer_values, *bounds, generator=generator
    )


def _api_uniform(self, a=0.0, b=1.0, generator=None):
    from ..nn_init import _uniform_values
    return _random_inplace(self, _uniform_values, a, b, generator=generator)


def _api_exponential(self, lambd=1.0, *, generator=None):
    from ..nn_init import _exponential_values
    return _random_inplace(self, _exponential_values, lambd, generator=generator)


def _api_tolist(self):
    if getattr(self, '_torch_0d', False):
        return self.item()
    if _owner.jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import guarded_array

        array = guarded_array(self)
        if array is not None:
            return array.tolist()
    return _internal_host_numpy(self).tolist()


_FAST_CONTIGUOUS = None
_NATIVE_CONTIGUOUS = None


def _api_contiguous(self, memory_format=CONTIGUOUS_FORMAT):
    if getattr(self, "_torch_wrapper_meta", None) is not None:
        from ...wrapper_subclass import _w_contiguous
        return _w_contiguous(self, memory_format=memory_format)
    """Torch's ``contiguous``: the same tensor when already contiguous, else a copy.

    A Jittor Var can carry storage smaller than its logical shape -- ``broadcast``
    and the strided slicing views do -- and torch code relies on ``contiguous()``
    to materialize exactly that. Returning ``self`` unconditionally made it a
    silent no-op: the following ``reshape``/``view`` failed with "call
    contiguous() first" while the call meant to fix the layout did nothing.
    A Var whose storage already matches its shape is still returned unchanged,
    so the hot ``transpose(...).contiguous()`` path keeps its zero-copy behavior.

    Channels-last 3D uses NDHWC storage behind the same NCDHW logical axes.
    Both copy paths use the tensor's own placement.
    """
    if memory_format is CONTIGUOUS_FORMAT:
        if self._storage_is_contiguous():
            return self
    elif memory_format is PRESERVE_FORMAT:
        if self._storage_is_contiguous():
            return self
        raise RuntimeError("preserve memory format is unsupported by the contiguous operator")
    elif memory_format is CHANNELS_LAST:
        return self if is_channels_last(self) else _to_channels_last(None, self, True, CHANNELS_LAST)
    elif memory_format is CHANNELS_LAST_3D:
        return self if is_channels_last_3d(self) else _to_channels_last(None, self, True, CHANNELS_LAST_3D)
    else:
        raise TypeError(
            f"contiguous(): argument 'memory_format' must be torch.memory_format, not {type(memory_format).__name__}"
        )
    if hasattr(self, "_has_conj_in_view") and self._has_conj_in_view():
        return self.clone(memory_format=CONTIGUOUS_FORMAT)
    fast = _FAST_CONTIGUOUS
    if fast is not None and _owner.jt.contiguous is _NATIVE_CONTIGUOUS:
        if self.ndim == 4 and _owner.jt.flags.no_grad and self.placement_backend == 1:
            if _owner.jt.flags.keep_graph == 2:
                from jittor.backends.cuda.kernels.nn.cudnn_attention_cuda import contiguous_attention_output

                ready = contiguous_attention_output(self)
                if ready is not None:
                    return ready
            from jittor.backends.cuda.kernels.nn.short_attention_cuda import try_contiguous

            ready = try_contiguous(self)
            if ready is not None:
                return ready
        context = get_install_context(_owner.jt)
        result = fast(self, context.state["Var"])
        if result is not None:
            return result
    with _new_scope(self, None):
        return _owner.jt.contiguous(self)


def _api_argwhere(input):
    return _nonzero(input, as_tuple=False)


def _api_argwhere_alias(self):
    return _nonzero(self, as_tuple=False)


def _api_hash(self):
    return id(self)


def _api_nelement(self):
    return int(self.numel())


def _api_array(self, dtype=None):
    # The NumPy protocol (``np.asarray(t)``, ``np.einsum`` on tensors) refuses
    # a tensor that requires grad, as torch does. Converting it silently
    # detached the value: callers that rely on the refusal to fall back from a
    # NumPy routine to a differentiable path lost every gradient through it. ``Tensor.numpy()`` itself stays permissive
    # because the frontend's own printing and ``tolist`` go through it.
    # Only while grad mode is on: torch accepts it under no_grad().
    if bool(getattr(self, "requires_grad", False)) and not _owner.jt.flags.no_grad:
        raise RuntimeError(
            "Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.")
    _native_array = get_install_context(_owner.jt).state["tensor_native_api"]["_native_array"]
    return _native_array(self, dtype)


_api_array.__qualname__ = "Tensor.__array__"


def _api_bool(self):
    # torch converts any one-element tensor, float and complex included
    # (``if t.real:``). Jittor's native rule accepts
    # only integer/bool Vars, which made such code raise TypeError instead.
    count = int(self.numel())
    if count == 0:
        raise RuntimeError("Boolean value of Tensor with no values is ambiguous")
    if count != 1:
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
    return bool(self.item())


def _api_ndimension(self):
    # torch's spelling of ``dim()``.
    return int(self.ndim)


def _api_is_floating_point(self):
    return _jittor_dtype_name(self.dtype) in _FP_DTYPES


def _api_is_complex(self):
    return _jittor_dtype_name(self.dtype) in ('complex64', 'complex128')


def _api_is_signed(self):
    return _jittor_dtype_name(self.dtype) not in ('bool', 'uint8', 'uint16', 'uint32', 'uint64')


def _api_storage(self):
    from ..core import TypedStorage
    return TypedStorage(_var=self, dtype=self.dtype)


def _api_untyped_storage(self):
    from ..core import UntypedStorage
    return UntypedStorage(_var=self)


def _api_storage_type(self):
    from ..core import _DTYPE_TO_STORAGE_CLS, FloatStorage
    return _DTYPE_TO_STORAGE_CLS.get(_jittor_dtype_name(self.dtype), FloatStorage)


def _api_resize_as_(self, the_template, memory_format=None):
    if not isinstance(the_template, _NativeVar):
        raise TypeError(
            f"resize_as_(): argument 'the_template' (position 1) must be Tensor, not {type(the_template).__name__}"
        )
    if memory_format is not None and type(memory_format) is not _MemoryFormat:
        raise TypeError(
            f"resize_as_(): argument 'memory_format' must be torch.memory_format, not {type(memory_format).__name__}"
        )
    if memory_format is PRESERVE_FORMAT:
        if is_channels_last(the_template) and suggests_channels_last(the_template, CHANNELS_LAST):
            memory_format = CHANNELS_LAST
        elif is_channels_last_3d(the_template) and suggests_channels_last(the_template, CHANNELS_LAST_3D):
            memory_format = CHANNELS_LAST_3D
        else:
            memory_format = CONTIGUOUS_FORMAT
    return self.resize_(tuple(int(d) for d in the_template.shape), memory_format=memory_format)


def _api_data_ptr(self):
    if getattr(self, "_is_meta", False):
        return 0
    if int(self._physical_storage_nbytes()) == 0:
        return 0
    _owner.jt.graph_replay_barrier("Tensor.data_ptr exposes storage to an external consumer")
    return int(self._storage_address)


def _api_share_memory(self):
    from ...frontend import share_tensor_memory
    with _internal_numpy_export_scope():
        return share_tensor_memory(self)


def _api_is_shared(self):
    from ...frontend import shared_memory_owner
    return bool(self.is_cuda) or shared_memory_owner(self) is not None


def _api_is_contiguous(self, memory_format=CONTIGUOUS_FORMAT):
    if memory_format is CONTIGUOUS_FORMAT or memory_format is PRESERVE_FORMAT:
        layout = getattr(self, "_jittor_torch_meta_layout", None)
        if layout is not None:
            expected = 1
            shape = tuple(self.shape)
            if 0 in shape:
                return True
            for size, stride in reversed(tuple(zip(shape, layout[0]))):
                if size > 1 and stride != expected:
                    return False
                expected *= size
            return True
        return self._storage_is_contiguous()
    if memory_format is CHANNELS_LAST:
        return is_channels_last(self)
    if memory_format is CHANNELS_LAST_3D:
        return is_channels_last_3d(self)
    raise TypeError(
        f"is_contiguous(): argument 'memory_format' must be torch.memory_format, not {type(memory_format).__name__}"
    )


def _api_version(self):
    """Read the sole native shared logical-write counter without a Python cache."""
    native = get_install_context(_owner.jt).state["tensor_native_api"]
    return native["_native_inplace_version"].__get__(self, type(self))


def _api_is_leaf(self):
    # A shape-preserving expand is a forwarded broadcast inside Jittor, but
    # torch models it as a view: the Python result carries the synthetic
    # ExpandBackward so is_leaf answers False without touching the source Var.
    state = getattr(self, "__dict__", None)
    if state is not None and state.get("_torch_synthetic_grad_fn") is not None:
        return False
    return bool(self.is_backward_leaf)


def _api_is_quantized(self):
    # Native Var does not represent quantized tensor storage.
    return False


def _api_is_sparse(self):
    # Native Var storage is dense; unsupported sparse factories never produce
    # a Var whose storage this capability query could misclassify.
    return False


def _api_layout(self):
    return get_install_context(_owner.jt).target_namespace.strided


def _api_retains_grad(self):
    return bool(getattr(self, '_torch_retains_grad', False))


def _api_is_cpu(self):
    return not getattr(self, "_is_meta", False) and not _is_cuda(self)


def _api_is_mps(self):
    return False


def _api_is_xpu(self):
    return False


def _api_is_meta(self):
    return bool(getattr(self, '_is_meta', False))


def _api_get_device(self):
    return _var_get_device(self)


def _api_storage_offset(self):
    layout = getattr(self, "_jittor_torch_meta_layout", None)
    return layout[1] if layout is not None else int(self._storage_offset())


def _api_reduce_ex(self, protocol):
    del protocol
    from ...frontend import reduce_tensor
    with _internal_numpy_export_scope():
        return reduce_tensor(self)


def _api_reduce(self):
    return (_owner._rebuild_var_from_numpy, (_internal_host_numpy(self), _jittor_dtype_name(self.dtype)))


def _api_format(self, format_spec):
    if self.ndim == 0 or (getattr(self, "_torch_0d", False) and int(self.numel()) == 1):
        return self.item().__format__(format_spec)
    if format_spec == "":
        return str(self)
    raise TypeError("unsupported format string passed to Tensor.__format__")


def _api_int(self):
    if int(self.numel()) != 1:
        raise ValueError("only one element tensors can be converted to Python scalars")
    dt_name = _jittor_dtype_name(self.dtype)
    value = self.item()
    if dt_name.startswith("complex"):
        value = complex(value)
        if value.imag != 0.0 or not (-2 ** 63 <= value.real < 2 ** 63) or value.real != value.real:
            raise RuntimeError("value cannot be converted to type int64_t without overflow")
        return int(value.real)
    if dt_name == "uint64" and int(value) > 2 ** 63 - 1:
        raise RuntimeError("value cannot be converted to type int64_t without overflow")
    return int(value)


def _api_float(self):
    if int(self.numel()) != 1:
        raise ValueError("only one element tensors can be converted to Python scalars")
    value = self.item()
    if _jittor_dtype_name(self.dtype).startswith("complex"):
        value = complex(value)
        if value.imag != 0.0:
            raise RuntimeError("value cannot be converted to type double without overflow")
        value = value.real
    return float(value)


def _api_complex(self):
    if int(self.numel()) != 1:
        raise ValueError("only one element tensors can be converted to Python scalars")
    return complex(self.item())


def _api_copy(self):
    detached = self.detach()
    if getattr(self, "requires_grad", False):
        detached.requires_grad_(True)
    if getattr(self, "_torch_0d", False):
        detached._torch_0d = True
    parameter_type = type(self)
    if (getattr(parameter_type, "_torch_is_base_parameter", False)
            or getattr(self, "_is_param", False)):
        return parameter_type(detached, requires_grad=bool(self.requires_grad))
    return detached


def _api_deepcopy(self, memo):
    if id(self) in memo:
        return memo[id(self)]
    if not self.is_leaf:
        raise RuntimeError(
            "Only Tensors created explicitly by the user (graph leaves) support the deepcopy protocol at the moment"
        )
    if getattr(self, "_is_meta", False):
        from ...frontend import deepcopy_tensor
        with _internal_numpy_export_scope():
            return deepcopy_tensor(self, memo)
    import copy as _pycopy
    from ...frontend import set_requires_grad_raw
    from ...tensor_object_state import TensorObjectState, get_tensor_object_state

    target = get_install_context(_owner.jt).target_namespace
    st_obj = _Storage(self)
    phys_nbytes = st_obj.nbytes()
    dsize = _storage_dsize(self)
    dt_name = _jittor_dtype_name(self.dtype)
    shp = tuple(int(s) for s in self.shape)
    strides = tuple(int(s) for s in self.stride())
    off = int(self.storage_offset())

    with _owner.tensor_frontend(type(self), device=self.device, like=self):
        if phys_nbytes == 0 or int(self.numel()) == 0 and off == 0:
            new_flat = target.empty((0,), dtype=self.dtype, device=self.device)
            if shp == (0,):
                result = new_flat
            else:
                result = target.empty(shp, dtype=self.dtype, device=self.device)
        else:
            skey = ("_jt_deepcopy_storage", st_obj.data_ptr(), str(self.device), dt_name, phys_nbytes)
            new_flat = memo.get(skey)
            if new_flat is None:
                flat_src = st_obj._flat_var()
                if _jittor_dtype_name(flat_src.dtype) != dt_name:
                    flat_cnt = phys_nbytes // dsize
                    flat_src = _owner.jt.reinterpret_view(flat_src, (flat_cnt,), dt_name)
                new_flat = flat_src.detach().clone()
                new_flat = _NativeVar.stop_grad(new_flat)
                memo[skey] = new_flat
            if off == 0 and len(shp) == 1 and strides == (1,) and shp[0] == int(new_flat.numel()) and id(self) == id(st_obj._root_var()):
                result = new_flat
            else:
                result = new_flat.as_strided(shp, strides, off).detach()
                result = _NativeVar.stop_grad(result)
        if type(result) is not type(self):
            result = type(self)(result)
            result = _NativeVar.stop_grad(result)
        set_requires_grad_raw(_owner.jt, result, bool(self.requires_grad))
        if result.requires_grad:
            _register_leaf(result)

    memo[id(self)] = result
    raw_dict = dict(getattr(self, "__dict__", {}))
    raw_dict.pop("_jittor_conv_filter", None)
    raw_dict.pop("_torch_object_state", None)
    raw_dict.pop("_numpy_base_ref", None)
    if raw_dict:
        result.__dict__.update(_pycopy.deepcopy(raw_dict, memo))
    orig_state = get_tensor_object_state(self)
    if orig_state is not None:
        copied = TensorObjectState()
        copied.scalar_marker = orig_state.scalar_marker
        copied.force_cpu = orig_state.force_cpu
        copied.force_cuda = orig_state.force_cuda
        copied.retains_grad = orig_state.retains_grad
        if orig_state.grad is not None:
            copied.grad = _pycopy.deepcopy(orig_state.grad, memo)
        result.__dict__["_torch_object_state"] = copied
    return result


def _api_dlpack_device(self):
    from ..utilities import DLDeviceType
    dev_t, dev_id = self.dlpack_device()
    return (DLDeviceType(int(dev_t)), int(dev_id))


def _api_dlpack(self, *, stream=None, max_version=None, dl_device=None, copy=None):
    if bool(getattr(self, "requires_grad", False)):
        raise BufferError("Can't export tensors that require gradient, use tensor.detach()")
    src = self
    if dl_device is not None:
        req_t, req_id = int(dl_device[0]), int(dl_device[1])
        cur_t, cur_id = self.dlpack_device()
        if (req_t, req_id) != (int(cur_t), int(cur_id)):
            if req_t == 1:
                src = self.detach().cpu()
            elif req_t == 2:
                src = self.detach().to(f"cuda:{req_id}")
            else:
                raise BufferError(f"Unsupported dl_device={dl_device} for __dlpack__")
            return src.dlpack(stream=stream, max_version=max_version, dl_device=dl_device, copy=False if copy is True else copy)
    return src.dlpack(stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)


def _api_is_nested(self):
    return False


def _cast_byte(self):
    return _cast_if_needed(self, 'uint8')


def _cast_char(self):
    return _cast_if_needed(self, 'int8')


def _cast_short(self):
    return _cast_if_needed(self, 'int16')


def _cast_int(self):
    return _cast_if_needed(self, 'int32')


def _cast_long(self):
    return _cast_if_needed(self, 'int64')


def _cast_half(self):
    return _cast_if_needed(self, 'float16')


def _cast_float(self):
    return interleaved_rope.tag_float(self, _cast_if_needed(self, 'float32'))


def _cast_double(self):
    return _cast_if_needed(self, 'float64')


def _cast_bfloat16(self):
    return _cast_if_needed(self, 'bfloat16')


def _cast_bool(self):
    return _cast_if_needed(self, 'bool')


_CAST_APIS = {
    'byte': _cast_byte,
    'char': _cast_char,
    'short': _cast_short,
    'int': _cast_int,
    'long': _cast_long,
    'half': _cast_half,
    'float': _cast_float,
    'double': _cast_double,
    'bfloat16': _cast_bfloat16,
    'bool': _cast_bool,
}

def _api_neg_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_neg_)
    return _ip(self, -_inplace_view_input(self))


class _InplaceHardsigmoidMask(_owner.jt.Function):
    """In-place Hardsigmoid saving only a pre-mutation 1-byte bool mask.

    Matches PyTorch FP32 opmath bounds (-3 < x < 3, so nextafter(3.0, -inf)
    keeps grad 1/6) and leaves `y` unpinned so `y.add_(1)` succeeds.
    """

    def execute(self, x):
        from jittor._runtime.dispatch import backend_op
        dtype = _jittor_dtype_name(x.dtype)
        compare = x.float32() if dtype in ("float16", "bfloat16") else x
        self._in_range = ((compare > -3.0) & (compare < 3.0)).detach()
        xd = x.detach()
        res = backend_op("unary_ext")(xd, 29, 0.0, 0.0, 0)
        if res is None:
            res = _owner.jt.nn.hardsigmoid(xd)
        res.start_grad()
        return res

    def grad(self, grad_out):
        scaled = grad_out * (1.0 / 6.0)
        return _owner.jt.ternary(self._in_range, scaled, _owner.jt.zeros_like(grad_out))


def _api_reciprocal_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_reciprocal_)
    from jittor._runtime.dispatch import backend_op
    self._check_inplace_autograd()
    src = _inplace_view_input(self)
    res = backend_op("unary_ext")(src, 8, 0.0, 0.0, 0)
    if res is not None:
        return _ip(self, res, preserve_storage=True)
    return _ip(self, 1.0 / _inplace_saved_input(self, self), preserve_storage=True)


def _api_rsqrt_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_rsqrt_)
    self._check_inplace_autograd()
    return _ip(self, _owner.jt.rsqrt(_inplace_view_input(self)), preserve_storage=True)


def _api_hardsigmoid_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_hardsigmoid_)
    if not _owner.jt.flags.no_grad and self.requires_grad:
        self._check_inplace_autograd()
        if self._view_base_is_trainable_leaf():
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
        return _ip(self, _InplaceHardsigmoidMask.apply(_inplace_view_input(self)), preserve_storage=True)
    return _ip(self, _owner.jt.nn.hardsigmoid(_inplace_view_input(self)), preserve_storage=True)


def _api_hardswish_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_hardswish_)
    self._check_inplace_autograd()
    return _ip(self, _owner.jt.nn.hardswish(_inplace_saved_input(self, self)),
               preserve_storage=True)


def _api_log2_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_log2_)
    self._check_inplace_autograd()
    return _ip(self, _owner.jt.log2(_inplace_saved_input(self, self)),
               preserve_storage=True)


_UNARY_INPLACE_APIS = {
    'neg_': _api_neg_,
    'reciprocal_': _api_reciprocal_,
    'rsqrt_': _api_rsqrt_,
    'hardsigmoid_': _api_hardsigmoid_,
    'hardswish_': _api_hardswish_,
    'log2_': _api_log2_,
}

from .autograd_api import (
    _TorchGradFn,
    _attach_expand_grad_fn,
    _backward,
    _fill_opt_grads,
    _grad_fn,
    _grad_get,
    _grad_set,
    _optimizer_maybe_has_fsdp_params,
    _register_leaf,
    _register_post_accumulate_grad_hook as _register_post_accumulate_grad_hook,
    _retain_grad,
    _rg_get,
    _rg_set,
    requires_grad_,
)

def _api_log_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_log_)
    return _ip(self, _owner.jt.log(_inplace_saved_input(self, self)))

def _api_exp_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_exp_)
    return _ip(self, _owner.jt.exp(_inplace_view_input(self)))

def _api_sqrt_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_sqrt_)
    return _ip(self, _owner.jt.sqrt(_inplace_view_input(self)))

def _api_erf_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_erf_)
    return _ip(self, _owner.jt.erf(_inplace_saved_input(self, self)))

def _api_erfinv_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_erfinv_)
    return _ip(self, _owner.jt.erfinv(_inplace_view_input(self)))

def _api_deg2rad_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_deg2rad_)
    return _ip(self, _owner.jt.deg2rad(_inplace_view_input(self)))

def _api_rad2deg_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_rad2deg_)
    return _ip(self, _owner.jt.rad2deg(_inplace_view_input(self)))


def _triangular_inplace(self, diagonal, upper):
    if self.ndim >= 2 and _maybe_overlapping_view(self):
        self._check_inplace_autograd()
        if not _owner.jt.flags.no_grad and self.requires_grad:
            if self._view_base_is_trainable_leaf():
                raise RuntimeError(
                    "a view of a leaf Variable that requires grad is being used in an in-place operation."
                )
            _expanded_write_error()
        rows, cols = int(self.shape[-2]), int(self.shape[-1])
        if rows == 0 or cols == 0:
            self._bump_inplace_version()
            return self
        from jittor._core.var import device_scope_like
        with device_scope_like(self, prefer_reference=True), _owner.jt.no_grad():
            r = _owner.jt.arange(rows).reshape((rows, 1))
            c = _owner.jt.arange(cols).reshape((1, cols))
            zero_mask = (c < r + diagonal) if upper else (c > r + diagonal)
            if self.ndim > 2:
                zero_mask = zero_mask.reshape((1,) * (self.ndim - 2) + (rows, cols))
            if not bool(zero_mask.any().item()):
                self._bump_inplace_version()
                return self
        return _write_overlapping_view(self, 0, mask=zero_mask, fill=True)
    recv = _inplace_view_input(self)
    return _ip(self, recv.triu(diagonal) if upper else recv.tril(diagonal))


def _api_tril_(self, diagonal=0):
    return _triangular_inplace(self, diagonal, upper=False)


def _api_triu_(self, diagonal=0):
    return _triangular_inplace(self, diagonal, upper=True)


def _api_abs_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_abs_)
    return _ip(self, _owner.jt.abs(_inplace_saved_input(self, self)))

def _api_round_(self):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_inplace("round_", "default", (self,))
        if handled:
            return result
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_round_)
    out = _ip(self, _owner.jt.round(_inplace_view_input(self)))
    if not _owner.jt.flags.no_grad and out.requires_grad:
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "unary.round")
    return out


def _api_floor_(self):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_inplace("floor_", "default", (self,))
        if handled:
            return result
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_floor_)
    out = _ip(self, _owner.jt.floor(_inplace_view_input(self)))
    if not _owner.jt.flags.no_grad and out.requires_grad:
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "unary.floor")
    return out


def _api_ceil_(self):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_inplace("ceil_", "default", (self,))
        if handled:
            return result
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_ceil_)
    out = _ip(self, _owner.jt.ceil(_inplace_view_input(self)))
    if not _owner.jt.flags.no_grad and out.requires_grad:
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "unary.ceil")
    return out


def _api_trunc_(self):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_inplace("trunc_", "default", (self,))
        if handled:
            return result
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_trunc_)
    from ..core import _trunc_impl
    out = _ip(self, _trunc_impl(_inplace_view_input(self)))
    if not _owner.jt.flags.no_grad and out.requires_grad:
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "fn:_Trunc")
    return out


def _api_sign_(self):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_inplace("sign_", "default", (self,))
        if handled:
            return result
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_sign_)
    from ..core import _sign_impl
    out = _ip(self, _sign_impl(_inplace_view_input(self)))
    if not _owner.jt.flags.no_grad and out.requires_grad:
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "fn:_Sign")
    return out


def _api_sigmoid_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_sigmoid_)
    return _ip(self, _owner.jt.sigmoid(_inplace_view_input(self)))

def _api_tanh_(self):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _api_tanh_)
    return _ip(self, _owner.jt.tanh(_inplace_view_input(self)))

_UNARY_INPLACE_APIS.update({
    'log_': _api_log_,
    'exp_': _api_exp_,
    'sqrt_': _api_sqrt_,
    'abs_': _api_abs_,
    'erf_': _api_erf_,
    'erfinv_': _api_erfinv_,
    'deg2rad_': _api_deg2rad_,
    'rad2deg_': _api_rad2deg_,
    'sigmoid_': _api_sigmoid_,
    'tanh_': _api_tanh_,
    'round_': _api_round_,
    'floor_': _api_floor_,
    'ceil_': _api_ceil_,
    'trunc_': _api_trunc_,
    'sign_': _api_sign_,
})
