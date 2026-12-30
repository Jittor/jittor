from collections import OrderedDict

from ._indexing import broadcast_indices, indexed_shape
from ._attributes import attribute_program
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like
import jittor as jt
import numpy as np


from ._code import acl_code as setitem_cmd


from ._code import acl_code as setitem_forward
from .gather_scatter_op import IndexCopyACL
from ._slices import normalize_indices


from .._soc import kernel_available, soc_name


_SINGLE_AXIS_NORM_CACHE = OrderedDict()
_SINGLE_AXIS_NORM_CACHE_MAX = 16


def _validate_index_bounds(index, dim_size):
    with device_scope_like(index, prefer_reference=True), jt.no_grad():
        # Some ACL runtimes silently wrap out-of-range indices, even in
        # checked mode. Compare at the original coordinate width and read
        # just the reduced status. A bool reduction is unreliable on ACL.
        size = jt.array(dim_size, dtype=index.dtype)
        lower = jt.array(-dim_size, dtype=index.dtype)
        invalid = (index < lower) | (index >= size)
        if invalid.int32().max().item():
            raise IndexError(f"Index out of range for axis of size {dim_size}")
        return size


def _normalize_checked_index(index, dim_size, operation="write"):
    """Validate eager coordinates or register checks on the staged replay input."""
    if not index.numel():
        return index
    if jt.core.graph_capture_active():
        raise RuntimeError(f"ACL indexed {operation}s require bounds checks before graph recording")
    if jt.core._state_capture_active():
        from jittor._runtime import step_capture

        if not step_capture.active():
            raise RuntimeError(f"ACL indexed {operation}s require staged step validation")

        def validate():
            _validate_index_bounds(index, dim_size)

        if index.is_finished:
            # Validate once per unique leaf and axis during tracing, then
            # again after input staging, before each replay submits an indexed operation.
            key = ("acl_checked_index", id(index), index.var_ptr,
                   tuple(index._step_guarded_storage_version()), dim_size)
            step_capture.validate_capture_leaves(key, validate, watched_vars=(index,))
        else:
            # A derived index cannot be checked before its producer executes.
            step_capture.validate_refused_now(f"dynamic ACL {operation} indices require eager validation",
                                              validate)
        size = None
    else:
        if jt.flags.keep_graph:
            jt.graph_replay_barrier(f"ACL indexed {operation}s require bounds validation on replay")
        size = _validate_index_bounds(index, dim_size)
    with device_scope_like(index, prefer_reference=True), jt.no_grad():
        if size is None:
            size = jt.array(dim_size, dtype=index.dtype)
        zero = jt.array(0, dtype=index.dtype)
        return jt.ternary(index < zero, index + size, index).stop_grad()


def normalize_acl_single_axis_index(index, dim_size, *, operation="write"):
    """Check and normalize a single axis before an ACL gather or indexed write.

    Uses a bounded LRU cache keyed by object identity, storage version, dtype,
    device, and axis length. Storing a strong reference to ``index`` in the
    cache entry prevents both Python ``id()`` and C++ slab ``var_ptr`` reuse
    from aliasing a live cache entry.
    """
    dim_size = int(dim_size)
    # A replay overwrites staged input bytes without changing the holder.
    # Never reuse an eager normalization or cache a captured expression.
    if jt.flags.keep_graph or jt.core._state_capture_active() or jt.core.graph_capture_active():
        return _normalize_checked_index(index, dim_size, operation)
    # A host-visible alias can change without bumping the storage version.
    ver = tuple(index._host_cache_version())
    if not ver:
        return _normalize_checked_index(index, dim_size, operation)
    dt = _jittor_dtype_name(index.dtype)
    dev_id = int(getattr(index, "device_id", -1))
    key = (id(index), ver, dt, dev_id, dim_size)
    cached = _SINGLE_AXIS_NORM_CACHE.get(key)
    if (cached is not None and cached[0] is index
            and cached[2] == tuple(cached[1]._host_cache_version())):
        _SINGLE_AXIS_NORM_CACHE.move_to_end(key)
        return cached[1]
    norm = _normalize_checked_index(index, dim_size, operation)
    norm_ver = tuple(norm._host_cache_version())
    if not norm_ver or ver != tuple(index._host_cache_version()):
        return norm
    if len(_SINGLE_AXIS_NORM_CACHE) >= _SINGLE_AXIS_NORM_CACHE_MAX:
        _SINGLE_AXIS_NORM_CACHE.popitem(last=False)
    _SINGLE_AXIS_NORM_CACHE[key] = (index, norm, norm_ver)
    return norm


def _single_axis_index_copy(x, slices, value):
    """Select the exact-shape inference assignment, otherwise keep setitem.

    One 1-D index and full slices on the remaining axes describe index_copy.
    Building a coordinate tensor for every axis makes IndexPut materialize a
    grid as large as the source. IndexCopy consumes the one index directly,
    with the same independent output and a scalar bounds check on cache miss.
    """
    if not (
        getattr(jt.flags, "no_grad", 0)
        and isinstance(value, jt.Var)
        and _jittor_dtype_name(value.dtype) == _jittor_dtype_name(x.dtype)
        and 0 < len(slices) <= x.ndim
        and all(size > 0 for size in x.shape)
    ):
        return None
    indexed_axis = None
    for dim, item in enumerate(slices):
        if isinstance(item, jt.Var):
            if indexed_axis is not None:
                return None
            indexed_axis = dim
        elif not (
            isinstance(item, slice)
            and item.start is None and item.stop is None and item.step is None
        ):
            return None
    if indexed_axis is None:
        return None
    index = slices[indexed_axis]
    if (index.ndim != 1 or int(index.shape[0]) == 0
            or _jittor_dtype_name(index.dtype) not in ("int32", "int64")):
        return None
    shape = list(x.shape)
    shape[indexed_axis] = int(index.shape[0])
    if list(value.shape) != shape:
        return None
    # setitem accepts negative indices; IndexCopy requires their nonnegative
    # counterparts. Share the bounded LRU helper so repeated KV layer writes on
    # the same position tensor normalize once per token, not per layer.
    dim_size = int(x.shape[indexed_axis])
    norm_idx = normalize_acl_single_axis_index(index, dim_size)
    return IndexCopyACL()(x, indexed_axis, norm_idx, value)


def _masked_scatter(x, mask, value):
    """Scatter a validated source into a copy of x, tracking the base read."""
    return setitem_cmd(
        "InplaceMaskedScatter",
        inputs=[x.contiguous(), mask, value.contiguous()],
        outputs=[jt.empty(x.shape, x.dtype)],
        attr_code='op.jt_name = "inplacemaskedscatter";',
    )[0]


def _positive_slice_index_copy(x, slices, value):
    """Avoid coordinate grids for exact-shape 310P inference slices.

    IndexCopy has no gradient contract here. Keep training, broadcasting,
    empty selections and general indexing on the established IndexPut path.
    """
    if not (
        soc_name().startswith("Ascend310P")
        and getattr(jt.flags, "no_grad", 0)
        and isinstance(value, jt.Var)
        and _jittor_dtype_name(x.dtype) in ("float16", "float32")
        and _jittor_dtype_name(value.dtype) == _jittor_dtype_name(x.dtype)
        and len(slices) == x.ndim
        and all(size > 0 for size in x.shape)
        and x._storage_is_contiguous() and value._storage_is_contiguous()
    ):
        return None
    axis = None
    bounds = None
    for dim, item in enumerate(slices):
        if not isinstance(item, slice):
            return None
        start, stop, step = item.indices(x.shape[dim])
        if step <= 0:
            return None
        if (start, stop, step) != (0, x.shape[dim], 1):
            if axis is not None:
                return None
            axis, bounds = dim, (start, stop, step)
    if axis is None or x.shape[axis] > 2147483647:
        return None
    count = len(range(*bounds))
    shape = list(x.shape)
    shape[axis] = count
    if count == 0 or list(value.shape) != shape:
        return None
    index = jt.array(np.arange(*bounds, dtype=np.int32))
    return IndexCopyACL()(x, axis, index, value)


def _broadcast_slice_value(value, logical_shape, storage_shape):
    """Validate assignment against the public slice, before adding CANN axes."""
    shape = tuple(value.shape)
    if len(shape) > len(logical_shape):
        raise RuntimeError("Data dimension not match")
    for size, extent in zip(reversed(shape), reversed(logical_shape)):
        if size >= 0 and extent >= 0 and size not in (1, extent):
            # Retain SetitemOp's shape diagnostics for both ACL writers.
            def display(dims):
                return "[" + "".join(f"{dim}," for dim in dims) + "]"

            raise RuntimeError(
                f"cannot assign a value of shape {display(shape)} "
                f"to a slice of shape {display(logical_shape)}"
            )
    return value.broadcast(logical_shape).reshape(storage_shape).contiguous()


def _is_basic_slice(index):
    indices = index if isinstance(index, tuple) else (index,)
    return all(isinstance(s, (slice, int)) or s is Ellipsis for s in indices)


def _slice_value(x, value, logical_shape, sizes, bool_payload):
    """Build a dense RHS in the strided writer's shape and storage dtype."""
    with device_scope_like(x, prefer_reference=True):
        if isinstance(value, (int, float)):
            # StridedSliceAssignV2 supports int8, but not bool. Cast to
            # truth *before* narrowing so both 256 and 0.5 stay true.
            if bool_payload:
                return (), jt.full(sizes, int(bool(value)), dtype="int8")
            return (), jt.full(sizes, value, dtype=x.dtype)
        if not isinstance(value, jt.Var):
            value = jt.array(value, dtype=x.dtype)
        shape = tuple(value.shape)
        if bool_payload:
            value = value.cast("bool").cast("int8")
        elif value.dtype != x.dtype:
            value = value.cast(x.dtype)
        return shape, _broadcast_slice_value(value, logical_shape, sizes)


class SetItemACL(jt.Function):
    def __init__(self):
        self.type_ = "notype"
        self.value_var = True

    def stride(self, x, dim):
        stride = 1
        for i in range(dim + 1, len(x.shape)):
            stride *= x.shape[i]
        return stride

    def execute(self, x, slices, value):
        self.x_shape = x.shape
        self.input_slice = slices
        if not isinstance(value, jt.Var):
            self.value_var = False
        if isinstance(slices, jt.Var):
            if _jittor_dtype_name(slices.dtype) == "bool":
                if 0 < slices.ndim < x.ndim:
                    if tuple(slices.shape) != tuple(x.shape[:slices.ndim]):
                        raise IndexError("setitem mask must match the indexed dimensions")
                    # A prefix mask selects whole trailing rows. Keep the
                    # nonzero coordinates paired, rather than constructing
                    # a Cartesian product of the indexed axes.
                    coordinates = slices.nonzero()
                    count = coordinates.shape[0]
                    self.type_ = "index"
                    self.value_shape = tuple(value.shape) if self.value_var else ()
                    if not isinstance(value, jt.Var):
                        value = jt.array(value, dtype=x.dtype)
                    value = value.broadcast((count,) + tuple(x.shape[slices.ndim:])).contiguous()
                    if count == 0:
                        return x.clone()
                    self.indices = [coordinates[:, axis].int32().contiguous()
                                    for axis in range(slices.ndim)]
                    return setitem_cmd(
                        "IndexPutImpl", inputs=[x.contiguous(), value] + self.indices,
                        outputs=[jt.empty(x.shape, x.dtype)],
                        attr_code='op.jt_name = "indexputimpl";',
                    )[0]
                scalar_value = isinstance(value, (int, float)) or (
                    isinstance(value, jt.Var) and value.ndim == 0)
                self.mask_scalar = scalar_value
                if isinstance(value, int) or isinstance(value, float):
                    # ACL masked-scatter consumes only as many source elements
                    # as the mask selects. Avoid reducing the bool mask here:
                    # bool reductions are not reliable on ACL, and a wrong zero
                    # count would silently turn a real assignment into a no-op.
                    value = jt.full((x.numel(),), value, dtype=x.dtype)
                elif scalar_value:
                    value = value.broadcast((x.numel(),)).contiguous()
                if slices.shape != x.shape:
                    raise ValueError("setitem mask shape must match input shape")
                if len(value.shape) != 1:
                    raise ValueError("setitem mask value must be 1D")
                if self.value_var and not scalar_value:
                    slices_len = slices.int32().sum().item()
                    if value.shape[0] != slices_len:
                        raise ValueError("setitem value length must equal selected elements")
                self.type_ = "mask"
                self.value_shape = () if scalar_value else value.shape
                return _masked_scatter(x, slices, value)

        bool_payload = _jittor_dtype_name(x.dtype) == "bool"
        if bool_payload and not (
            _is_basic_slice(slices)
            and kernel_available("StridedSliceAssignV2")
        ):
            # IndexPut and SoCs without the strided writer still need int32.
            # Normalize before narrowing, including fractional tensor values.
            if isinstance(value, jt.Var):
                value = value.cast("bool").int32()
            elif isinstance(value, (int, float)):
                value = int(bool(value))
            return SetItemACL()(x.int32(), slices, value).cast("bool")

        if not isinstance(slices, tuple):
            slices = (slices,)
        slices_list = normalize_indices(slices, x.shape)
        slices = tuple(slices_list)
        self.input_slice = slices

        direct = _single_axis_index_copy(x, slices, value)
        if direct is not None:
            return direct

        # A Var index mixed with trivial full-range slices on the other axes
        # (e.g. ``cache[:, :, position] = key_states`` for a static KV cache)
        # is not a StridedSliceAssignV2 case: StridedSliceAssignV2 only takes
        # Python-level begin/end/step, never a device-resident position
        # tensor. It is, however, exactly the index-put case already handled
        # below for an all-index subscript -- a full-range slice on axis
        # ``dim`` is the same index as ``jt.arange(x.shape[dim])`` on that
        # axis, broadcast against the other axes' indices. Reshaping each
        # axis's index onto its own axis (size 1 elsewhere) makes that
        # broadcast exact instead of colliding unrelated axes of the same
        # size, and is restricted to full-range slices: a partial slice
        # (``start``/``stop``/``step`` set) mixed with a Var index keeps
        # raising below -- its begin/end is itself dynamic in a way this
        # construction does not cover.
        _INT_INDEX_DTYPES = frozenset((
            "int8", "int16", "int32", "int64",
            "uint8", "uint16", "uint32",
        ))
        _WIDE_INT_DTYPES = frozenset(("int64", "uint32"))

        def _is_full_slice(s):
            return isinstance(s, slice) and s.start is None and s.stop is None and s.step is None

        def _is_int_index(s):
            return isinstance(s, int) and not isinstance(s, bool)

        def _is_int_var(s):
            return isinstance(s, jt.Var) and _jittor_dtype_name(s.dtype) in _INT_INDEX_DTYPES

        for axis, s in enumerate(slices_list):
            if isinstance(s, jt.Var):
                dt_name = _jittor_dtype_name(s.dtype)
                if dt_name == "bool":
                    # A vector consumes one input axis. Use its nonzero
                    # positions in the same broadcast subspace as other
                    # advanced indices, including an empty selection.
                    if s.ndim != 1 or any(item is None for item in slices_list):
                        raise NotImplementedError("mixed ACL writes require vector masks and no new axes")
                    if s.shape[0] != x.shape[axis]:
                        raise IndexError("boolean index length does not match indexed dimension")
                    positions = s.nonzero()
                    slices_list[axis] = positions.reshape((positions.shape[0],))
                elif dt_name not in _INT_INDEX_DTYPES:
                    raise IndexError(
                        f"tensors used as indices must be integer or boolean tensors, got {dt_name}"
                    )

        has_var_index = any(_is_int_var(s) for s in slices_list)
        mixable = has_var_index and all(
            _is_int_var(s) or _is_int_index(s) or _is_full_slice(s)
            for s in slices_list
        )
        if mixable:
            if len(slices_list) > x.ndim:
                raise IndexError("too many indices for tensor")
            # Follow PyTorch/NumPy advanced-indexing rules:
            # - All advanced indices (jt.Var and int) broadcast jointly into one
            #   subspace; scalar indices (Python int or 0-D jt.Var) remove their
            #   axis without causing non-adjacent tensor separation.
            # - If a full slice (`:`) sits strictly between two non-scalar tensor
            #   indices, the broadcast advanced subspace moves to axis 0; otherwise
            #   it stays at the position of the first non-scalar tensor index.
            # - Trailing full slices past the last advanced index stay implicit
            #   in aclnnIndexPutImpl.
            last_adv = max(
                dim for dim, s in enumerate(slices_list) if not _is_full_slice(s)
            )
            active_slices = slices_list[: last_adv + 1]
            adv_dims = [
                dim for dim, s in enumerate(active_slices) if not _is_full_slice(s)
            ]
            slice_dims = [
                dim for dim, s in enumerate(active_slices) if _is_full_slice(s)
            ]
            for dim in adv_dims:
                s = active_slices[dim]
                if _is_int_index(s):
                    dim_size = int(x.shape[dim])
                    if s < 0 or s >= dim_size:
                        raise IndexError(
                            f"index is out of bounds for dimension {dim} with size {dim_size}"
                        )
            adv_shape = broadcast_indices((active_slices[d] for d in adv_dims), "setitem")

            non_scalar_var_dims = [
                dim for dim, s in enumerate(active_slices)
                if isinstance(s, jt.Var) and s.ndim > 0
            ]
            if len(non_scalar_var_dims) >= 2:
                first_v, last_v = non_scalar_var_dims[0], non_scalar_var_dims[-1]
                has_intervening_slice = any(
                    _is_full_slice(active_slices[d]) for d in range(first_v + 1, last_v)
                )
            else:
                has_intervening_slice = False

            if not non_scalar_var_dims:
                leading_slice_dims = slice_dims
                trailing_slice_dims = []
            elif has_intervening_slice:
                leading_slice_dims = []
                trailing_slice_dims = slice_dims
            else:
                first_v = non_scalar_var_dims[0]
                leading_slice_dims = [d for d in slice_dims if d < first_v]
                trailing_slice_dims = [d for d in slice_dims if d > first_v]

            adv_ndim = len(adv_shape)
            n_lead = len(leading_slice_dims)
            n_trail = len(trailing_slice_dims)
            total_ndim = n_lead + adv_ndim + n_trail
            lead_shape = tuple(int(x.shape[d]) for d in leading_slice_dims)
            trail_slice_shape = tuple(int(x.shape[d]) for d in trailing_slice_dims)
            broadcast_shape = lead_shape + adv_shape + trail_slice_shape
            trailing_shape = tuple(int(d) for d in x.shape[last_adv + 1 :])
            logical_shape = broadcast_shape + trailing_shape
            put_value_shape = ((1,) + logical_shape) if total_ndim == 0 else logical_shape

            # Preserve 64-bit integer coordinates when any index Var is wide so
            # out-of-range int64 indices are never silently wrapped mod 2^32.
            index_dtype = (
                "int64"
                if any(
                    isinstance(active_slices[d], jt.Var)
                    and _jittor_dtype_name(active_slices[d].dtype) in _WIDE_INT_DTYPES
                    for d in adv_dims
                )
                else "int32"
            )

            slice_axis_map = {}
            for pos, d in enumerate(leading_slice_dims):
                slice_axis_map[d] = pos
            for pos, d in enumerate(trailing_slice_dims):
                slice_axis_map[d] = n_lead + adv_ndim + pos

            axis_indices = []
            for dim, s in enumerate(active_slices):
                if _is_full_slice(s):
                    shape = [1] * total_ndim
                    shape[slice_axis_map[dim]] = int(x.shape[dim])
                    idx = jt.arange(int(x.shape[dim])).cast(index_dtype).reshape(shape).contiguous()
                elif _is_int_index(s):
                    target = (1,) * (1 if total_ndim == 0 else total_ndim)
                    idx = jt.array([s], dtype=index_dtype).reshape(target).contiguous()
                else:
                    idx = s.cast(index_dtype)
                    if 0 not in logical_shape:
                        idx = _normalize_checked_index(idx, int(x.shape[dim]))
                    s_shape = tuple(int(d) for d in idx.shape)
                    if total_ndim == 0:
                        target = (1,)
                    else:
                        padded = (1,) * (adv_ndim - len(s_shape)) + s_shape
                        target = (1,) * n_lead + padded + (1,) * n_trail
                    if tuple(idx.shape) != target:
                        idx = idx.reshape(target)
                    idx = idx.contiguous()
                axis_indices.append(idx)

            if isinstance(value, (int, float, bool)):
                value = jt.full(put_value_shape, value, dtype=x.dtype)
                self.value_shape = tuple(logical_shape)
                self._reduced_value_shape = tuple(logical_shape)
            else:
                orig_shape = tuple(int(d) for d in value.shape)
                self.value_shape = orig_shape
                # Strip redundant leading singleton axes allowed by NumPy/PyTorch
                # assignment (e.g. RHS (1, 2) into selection (2,)) while rejecting
                # excess non-singleton leading axes explicitly.
                trimmed = orig_shape
                while len(trimmed) > len(logical_shape) and trimmed[0] == 1:
                    trimmed = trimmed[1:]
                if len(trimmed) > len(logical_shape) or any(
                    src != 1 and src != dst
                    for src, dst in zip(reversed(trimmed), reversed(logical_shape))
                ):
                    raise ValueError(
                        f"cannot broadcast value of shape {orig_shape} to {logical_shape}"
                    )
                self._reduced_value_shape = trimmed
                if value.dtype != x.dtype:
                    value = value.cast(x.dtype)
                if trimmed != orig_shape:
                    value = value.reshape(trimmed)
                value = value.broadcast(logical_shape)
                if total_ndim == 0:
                    value = value.reshape(put_value_shape)
                value = value.contiguous()

            self.indices = axis_indices
            self._grad_index_tuple = tuple(axis_indices)
            self._empty_index = (0 in logical_shape)
            self.type_ = "index"
            if self._empty_index:
                return x.clone()
            attr_code = """
            op.jt_name = "indexputimpl";
            """
            # IndexPutImpl's base is a tracked input. Match the ordinary
            # index branch so cache updates preserve all untouched slots.
            inputs = [x.contiguous(), value] + axis_indices
            outputs = [jt.empty(x.shape, x.dtype)]
            result = setitem_cmd(
                "IndexPutImpl", inputs=inputs, outputs=outputs, attr_code=attr_code
            )[0]
            return result

        # check slices contains slice type
        contains_slice = False
        for s in slices:
            if not isinstance(s, jt.Var) and (isinstance(s, slice) or s == Ellipsis):
                contains_slice = True
                break
        if all(isinstance(s, (int, slice)) or s is Ellipsis for s in slices):
            contains_slice = True
        if not contains_slice:
            indices = []
            value_shape = indexed_shape(x.shape, slices, "setitem")
            if isinstance(value, int) or isinstance(value, float):
                value = jt.full(value_shape, value)
                self.value_shape = value_shape
            else:
                # Pre-broadcast shape: grad reduces back to the caller's
                # value shape, not the broadcast index shape.
                self.value_shape = tuple(value.shape)
            for ii in slices:
                indices.append(jt.Var(ii).int32())
            if (
                isinstance(slices[0], jt.Var)
                or isinstance(slices[0], int)
                or isinstance(slices[0], list)
                or isinstance(slices[0], tuple)
            ):
                self.indices = indices
                self.type_ = "index"
                attr_code = f"""
                op.jt_name = "indexputimpl";
                """
                # base is a tracked input: the runner copies base -> out before
                # the in-place index-put (a write-only x.clone() output aliases
                # the base allocation and breaks view write-through).
                inputs = [x.contiguous(), value] + indices
                outputs = [jt.empty(x.shape, x.dtype)]
                result = setitem_cmd(
                    "IndexPutImpl", inputs=inputs, outputs=outputs, attr_code=attr_code
                )[0]
                # result.sync()
                return result
            raise NotImplementedError("ACL setitem index form is not supported")
        if not contains_slice:
            raise TypeError("setitem expects at least one slice index")
        x_dim = len(x.shape)
        if len(slices) < x_dim:
            slices += (slice(None, None, None),) * (x_dim - len(slices))
        if not kernel_available("StridedSliceAssignV2"):
            return self._setitem_slice_index_put(x, slices, value)
        sizes = []
        # 适配华为奇怪的要求，最后一个维度的step必须是1
        expand_dim = False
        if isinstance(slices[-1], slice):
            if slices[-1].step is not None and slices[-1].step != 1:
                slices = slices + (slice(None, None, None),)
                expand_dim = True

        elif isinstance(slices[-1], int):
            # 注意最后一个维度是数字
            slices = slices + (slice(None, None, None),)
            expand_dim = True
            # value = value.unsqueeze(-1)
        else:
            raise NotImplementedError("ACL setitem slice form is not supported")
        x_shape = list(x.shape)
        if expand_dim:
            x_shape.append(1)
            x = x.unsqueeze(-1)

        squeeze_dims = [dim for dim, s in enumerate(slices) if isinstance(s, int)]

        begins, ends, steps, dims = [], [], [], []
        if len(slices):
            for dim, s in enumerate(slices):
                if isinstance(s, int):
                    s = slice(s, s + 1, 1)
                if isinstance(s, jt.Var):
                    raise NotImplementedError("ACL setitem does not support Var slice indices")
                start, stop, step = s.indices(x_shape[dim])
                size = len(range(start, stop, step))
                sizes.append(size)
                begins.append(start)
                ends.append(stop)
                steps.append(step)
                dims.append(dim)
        else:
            sizes = [1]
            steps = [1]
        self.type_ = "slicev2"
        # Integer indices drop an axis in the public result. CANN keeps it
        # and may add a final unit-stride axis. Broadcast before restoring both.
        logical_shape = tuple(size for dim, size in enumerate(sizes)
                              if dim not in squeeze_dims and not (expand_dim and dim == len(sizes) - 1))
        self.value_shape, value = _slice_value(x, value, logical_shape, sizes, bool_payload)
        if 0 in sizes:
            self._empty_index = True
            return x.squeeze(-1).clone() if expand_dim else x.clone()
        attr_code = attribute_program(
            "StridedSliceAssignV2",
            {
                "begins": begins,
                "ends": ends,
                "steps": steps,
                "axes": dims,
            },
        )
        # A partial writer must depend on the entire initialized base. A
        # write-only clone output loses this dependency and may be zero-strided.
        base = x.cast("int8") if bool_payload else x
        inputs = [value, base.contiguous()]
        outputs = [jt.empty(base.shape, base.dtype)]
        result = setitem_forward(
            "StridedSliceAssignV2", inputs=inputs, outputs=outputs, attr_code=attr_code
        )[0]
        if expand_dim:
            result = result.squeeze(-1)
        if bool_payload:
            result = result.cast("bool")
        # result.sync()
        return result

    def _setitem_slice_index_put(self, x, slices, value):
        """Slice assignment through IndexPutImpl when the SoC's CANN opp lacks
        a strided-slice-assign kernel (Ascend310P). The slice lattice becomes
        broadcast integer index grids; trailing all-range dims stay implicit
        so IndexPutImpl leaves them to the value broadcast."""
        direct = _positive_slice_index_copy(x, slices, value)
        if direct is not None:
            return direct
        # Only dims before the last non-trivial one need index tensors.
        last = -1
        for dim, s in enumerate(slices):
            if isinstance(s, int):
                last = dim
            else:
                if not isinstance(s, slice):
                    raise NotImplementedError(
                        "ACL setitem does not support Var slice indices")
                start, stop, step = s.indices(x.shape[dim])
                if (start, stop, step) != (0, x.shape[dim], 1):
                    last = dim
        lattice = []
        indices = []
        for dim in range(last + 1):
            s = slices[dim]
            if isinstance(s, int):
                arr = np.array([s], dtype=np.int32)
            else:
                start, stop, step = s.indices(x.shape[dim])
                arr = np.arange(start, stop, step, dtype=np.int32)
            lattice.append(arr.size)
            shape = [1] * (last + 1)
            shape[dim] = arr.size
            indices.append(jt.array(arr.reshape(shape)))
        value_shape = lattice + list(x.shape[last + 1:])
        if isinstance(value, (int, float)):
            value = jt.full(value_shape, value, dtype=x.dtype)
            self.value_shape = tuple(value_shape)
        else:
            # Keep the pre-broadcast shape: grad must be reduced and reshaped
            # back to the caller's value shape, not the index lattice.
            self.value_shape = tuple(value.shape)
            # Integer indices remove axes from the assignment's public shape.
            # Broadcast there first, then restore the index lattice's singleton
            # axes; [rows] -> [rows, 1] must not expand into [rows, rows].
            logical_shape = tuple(size for dim, size in enumerate(value_shape)
                                  if not isinstance(slices[dim], int))
            value = _broadcast_slice_value(value, logical_shape, value_shape)
        self.type_ = "index"
        self.indices = indices
        if not indices:
            # All-trivial selection (`x[:] = v`): a broadcast copy, no index
            # tensors to hand to aclnnIndexPutImpl.
            return value.contiguous()
        attr_code = """
        op.jt_name = "indexputimpl";
        """
        # Same contract as the index branch above: base first, then value,
        # then one index tensor per constrained dim.
        inputs = [x.contiguous(), value] + indices
        outputs = [jt.empty(x.shape, x.dtype)]
        result = setitem_cmd(
            "IndexPutImpl", inputs=inputs, outputs=outputs, attr_code=attr_code
        )[0]
        return result

    def grad(self, grad_output):
        if self.type_ == "mask":
            mask = self.input_slice
            value_grad = None
            if self.value_var:
                if self.mask_scalar:
                    # A masked reduction also handles an empty selection
                    # without launching a zero-length masked-select operation.
                    value_grad = jt.where(mask, grad_output, 0).sum().reshape(())
                else:
                    value_grad = grad_output[mask]
            return jt.where(mask, 0, grad_output), None, value_grad
        if getattr(self, "_empty_index", False):
            value_grad = (
                jt.zeros(self.value_shape, dtype=grad_output.dtype)
                if self.value_var
                else None
            )
            return grad_output.clone(), None, value_grad
        grad_index = (
            self._grad_index_tuple
            if self.type_ == "index"
            and getattr(self, "_grad_index_tuple", None) is not None
            else self.input_slice
        )
        value_grad = None
        if self.value_var:
            value_grad = grad_output[grad_index]
            if self.type_ in ("slicev2", "index"):
                target_shape = getattr(self, "_reduced_value_shape", self.value_shape)
                while len(target_shape) > value_grad.ndim and target_shape[0] == 1:
                    target_shape = target_shape[1:]
                padded = (1,) * (value_grad.ndim - len(target_shape)) + target_shape
                axes = tuple(i for i, (actual, target) in enumerate(zip(value_grad.shape, padded))
                             if target == 1 and actual != 1)
                if axes:
                    value_grad = value_grad.sum(axes, keepdims=True)
                value_grad = value_grad.reshape(self.value_shape)
        base_grad = grad_output.clone()
        base_grad[grad_index] = 0
        return base_grad, None, value_grad
