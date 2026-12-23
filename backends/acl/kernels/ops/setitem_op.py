from collections import OrderedDict

from ._indexing import (broadcast_indices, check_mask_shape, expand_axes, full_slice,
                        indexed_shape, normalize_indices, single_tensor_axis)
from ._attributes import attribute_program
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like
import jittor as jt
import numpy as np


from ._code import acl_code as setitem_cmd


from ._code import acl_code as setitem_forward
from .gather_scatter_op import IndexCopyACL


from .._soc import kernel_available, soc_name


def _row_mask_index_copy(x, slices, value):
    """Assign x[..., row, mask] without expanding a grid of coordinates."""
    if not (isinstance(slices, tuple) and len(slices) == 3
            and slices[0] is Ellipsis and type(slices[1]) is int
            and isinstance(slices[2], jt.Var) and slices[2].ndim == 1
            and _jittor_dtype_name(slices[2].dtype) == "bool"
            and x.ndim >= 2 and isinstance(value, jt.Var)
            and _jittor_dtype_name(value.dtype) == _jittor_dtype_name(x.dtype)
            and _jittor_dtype_name(x.dtype) in ("int32", "int64")):
        return None
    _, row, mask = slices
    height, width = x.shape[-2:]
    if not -height <= row < height:
        raise IndexError("row index is out of bounds")
    check_mask_shape(mask, x.shape, x.ndim - 1)
    # Both axes collapse into the final index_copy axis. Each prefix
    # independently receives the same selected column indices.
    if row < 0:
        row += height
    prefix = tuple(x.shape[:-2])
    index = mask.nonzero()
    count = index.shape[0]
    if tuple(value.shape) != prefix + (count,):
        return None
    if count == 0 or 0 in prefix:
        return x.clone()
    index = index.reshape((count,)).int64() + row * width
    flat = x.contiguous().reshape(prefix + (height * width,))
    result = IndexCopyACL()(flat, flat.ndim - 1, index, value.contiguous())
    return result.reshape(x.shape)


_SINGLE_AXIS_NORM_CACHE = OrderedDict()
_SINGLE_AXIS_NORM_CACHE_MAX = 16


def normalize_acl_single_axis_index(index, dim_size):
    """Normalize negative 1-D indices for ACL single-axis index_copy/storage writes.

    Uses a bounded LRU cache keyed by object identity, storage version, dtype,
    device, and axis length. Storing a strong reference to ``index`` in the
    cache entry prevents both Python ``id()`` and C++ slab ``var_ptr`` reuse
    from aliasing a live cache entry.
    """
    dim_size = int(dim_size)
    ver = tuple(index._saved_storage_version())
    dt = _jittor_dtype_name(index.dtype)
    dev_id = int(getattr(index, "device_id", -1))
    key = (id(index), ver, dt, dev_id, dim_size)
    cached = _SINGLE_AXIS_NORM_CACHE.get(key)
    if cached is not None and cached[0] is index:
        _SINGLE_AXIS_NORM_CACHE.move_to_end(key)
        return cached[1]
    with device_scope_like(index), jt.no_grad():
        norm = (index + (index < 0).cast(index.dtype) * dim_size).stop_grad()
    if len(_SINGLE_AXIS_NORM_CACHE) >= _SINGLE_AXIS_NORM_CACHE_MAX:
        _SINGLE_AXIS_NORM_CACHE.popitem(last=False)
    _SINGLE_AXIS_NORM_CACHE[key] = (index, norm)
    return norm


def _single_axis_index_copy(x, slices, value):
    """Select the exact-shape inference assignment, otherwise keep setitem.

    One 1-D index and full slices on the remaining axes describe index_copy.
    Building a coordinate tensor for every axis makes IndexPut materialize a
    grid as large as the source. IndexCopy consumes the one index directly,
    with the same independent output and without reading indices on the host.
    """
    if not (
        getattr(jt.flags, "no_grad", 0)
        and isinstance(value, jt.Var)
        and _jittor_dtype_name(value.dtype) == _jittor_dtype_name(x.dtype)
        and 0 < len(slices) <= x.ndim
        and all(size > 0 for size in x.shape)
    ):
        return None
    selected = single_tensor_axis(slices, x.ndim, jt.Var)
    if selected is None:
        return None
    indexed_axis, index = selected
    if not index.shape[0] or _jittor_dtype_name(index.dtype) not in ("int32", "int64"):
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


class SetItemACL(jt.Function):
    def __init__(self):
        self.type_ = "notype"
        self.value_var = True

    def execute(self, x, slices, value):
        self.x_shape = x.shape
        self.input_slice = slices
        direct = _row_mask_index_copy(x, slices, value)
        if direct is not None:
            return direct
        if not isinstance(value, jt.Var):
            self.value_var = False
        if isinstance(slices, jt.Var):
            if _jittor_dtype_name(slices.dtype) == "bool":
                check_mask_shape(slices, x.shape)
                if 0 < slices.ndim < x.ndim:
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
                if len(value.shape) != 1:
                    raise ValueError("setitem mask value must be 1D")
                if self.value_var and not scalar_value:
                    slices_len = slices.int32().sum().item()
                    if value.shape[0] != slices_len:
                        raise ValueError("setitem value length must equal selected elements")
                self.type_ = "mask"
                self.value_shape = () if scalar_value else value.shape
                # base x is an explicit input so its data is materialized before
                # the in-place masked-scatter (the runner copies base->out first).
                inputs = [x.contiguous(), slices, value]
                outputs = [jt.empty(x.shape, x.dtype)]
                attr_code = f"""
                op.jt_name = "inplacemaskedscatter";
                """
                result = setitem_cmd(
                    "InplaceMaskedScatter", inputs=inputs, outputs=outputs, attr_code=attr_code
                )[0]
                return result

        if _jittor_dtype_name(x.dtype) == "bool":
            # CANN StridedSliceAssignV2 has no bool signature. Use its int32
            # signature, then restore the public bool result on the device.
            cast_value = value.int32() if isinstance(value, jt.Var) else value
            return SetItemACL()(x.int32(), slices, cast_value).cast("bool")

        if not isinstance(slices, tuple):
            slices = (slices,)
        slices = normalize_indices(x.shape, slices)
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
        # Adjacent tensor indices are paired. Only full slices introduce
        # independent axes. Do not turn x[rows, cols] into a Cartesian product.
        mixable = (any(isinstance(s, jt.Var) for s in slices)
                   and any(full_slice(s) for s in slices)
                   and all(isinstance(s, (jt.Var, int)) or full_slice(s) for s in slices))
        if mixable:
            ndim_idx = len(slices)
            axis_indices = []
            ok = True
            for dim, s in enumerate(slices):
                if isinstance(s, jt.Var):
                    if s.ndim > 1:
                        ok = False
                        break
                    idx = s.int32()
                    if idx.ndim == 1:
                        shape = [1] * ndim_idx
                        shape[dim] = idx.shape[0]
                        idx = idx.reshape(shape)
                elif isinstance(s, int):
                    idx = jt.Var(s).int32()
                else:  # a trivial full-range slice: every position on this axis
                    shape = [1] * ndim_idx
                    shape[dim] = x.shape[dim]
                    idx = jt.arange(x.shape[dim]).int32().reshape(shape)
                axis_indices.append(idx)
            broadcast_shape = broadcast_indices(axis_indices) if ok else None
            if broadcast_shape is not None:
                value_shape = list(broadcast_shape) + list(x.shape[ndim_idx:])
                if isinstance(value, (int, float)):
                    value = jt.full(value_shape, value, dtype=x.dtype)
                    self.value_shape = tuple(value_shape)
                else:
                    self.value_shape = tuple(value.shape)
                    value = value.broadcast(value_shape)
                self.indices = axis_indices
                self.type_ = "index"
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

        contains_slice = (any(isinstance(s, slice) for s in slices)
                          or all(isinstance(s, int) for s in slices))
        if not contains_slice:
            indices = []
            value_shape = indexed_shape(x.shape, slices, "setitem")
            if isinstance(value, int) or isinstance(value, float):
                value = jt.full(value_shape, value, x.dtype)
                self.value_shape = value_shape
            else:
                # Pre-broadcast shape: grad reduces back to the caller's
                # value shape, not the broadcast index shape.
                self.value_shape = tuple(value.shape)
                value = value.broadcast(value_shape).contiguous()
            for dim, item in enumerate(slices):
                index = item if isinstance(item, jt.Var) else jt.Var(item)
                index = jt.ternary(index < 0, index + x.shape[dim], index)
                indices.append(index.int32())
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
        slices = expand_axes(slices, x.ndim)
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
                size = (stop - start - 1) // step + 1
                sizes.append(size)
                begins.append(start)
                ends.append(stop)
                steps.append(step)
                dims.append(dim)
        else:
            sizes = [1]
            steps = [1]
        if not isinstance(value, jt.Var):
            value = jt.array(value, dtype=x.dtype)
        self.value_shape = tuple(value.shape)
        # Broadcast in the public (integer-index axes removed) slice shape,
        # then restore singleton axes required by the CANN assignment ABI.
        logical_shape = tuple(size for dim, size in enumerate(sizes)
                              if dim not in squeeze_dims and not (expand_dim and dim == len(sizes) - 1))
        value = value.broadcast(logical_shape).reshape(sizes).contiguous()
        self.type_ = "slicev2"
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
        # CANN's StridedSliceAssignV2 takes int8 but refuses bool, so a boolean
        # assignment goes through int8 and comes back. The value is normalized
        # to bool first: narrowing 256 straight to int8 would store a 0.
        bool_payload = _jittor_dtype_name(x.dtype) == "bool"
        base = x
        if bool_payload:
            base = x.cast("int8")
            value = value.cast("bool").cast("int8")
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
            value = value.broadcast(logical_shape).reshape(value_shape).contiguous()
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
        value_grad = None
        if self.value_var:
            value_grad = grad_output[self.input_slice]
            if self.type_ in ("slicev2", "index"):
                padded = (1,) * (value_grad.ndim - len(self.value_shape)) + self.value_shape
                axes = tuple(i for i, (actual, target) in enumerate(zip(value_grad.shape, padded))
                             if target == 1 and actual != 1)
                if axes:
                    value_grad = value_grad.sum(axes, keepdims=True)
                value_grad = value_grad.reshape(self.value_shape)
        base_grad = grad_output.clone()
        base_grad[self.input_slice] = 0
        return base_grad, None, value_grad
