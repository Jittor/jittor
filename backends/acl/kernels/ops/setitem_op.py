from collections import OrderedDict

from ._attributes import attribute_program
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like
import jittor as jt
import numpy as np


from ._code import acl_code as setitem_cmd


from ._code import acl_code as setitem_forward
from .gather_scatter_op import IndexCopyACL


from .._soc import kernel_available, soc_name


def caculate_shape(tensors):
    if isinstance(tensors, jt.Var):
        # tensors = tensors[0]
        return tensors.shape
    elif isinstance(tensors, (int, float)):
        return []
    elif isinstance(tensors, (list, tuple)):
        # return [caculate_shape(tensor) for tensor in tensors]
        sub_shape = caculate_shape(tensors[0])
        return [len(tensors)] + sub_shape
    else:
        raise TypeError("setitem does not support shape metadata for {}".format(type(tensors)))


def can_broadcast_and_shape(shape1, shape2):
    """
    检查两个张量是否可以广播，并返回广播后的形状。

    参数:
    - shape1: 第一个张量的形状（tuple 或 list）
    - shape2: 第二个张量的形状（tuple 或 list）

    返回:
    - can_broadcast: 布尔值，表示是否可以广播
    - broadcast_shape: 如果可以广播，返回广播后的形状；否则返回 None
    """
    # 将形状转换为元组，以防输入是列表
    shape1 = tuple(shape1)
    shape2 = tuple(shape2)

    # 使两个形状的长度一致，通过在前面补1
    len1, len2 = len(shape1), len(shape2)
    if len1 < len2:
        shape1 = (1,) * (len2 - len1) + shape1
    elif len2 < len1:
        shape2 = (1,) * (len1 - len2) + shape2

    broadcast_shape = []

    # 从最后一维开始检查每一维度
    for dim1, dim2 in zip(shape1, shape2):
        if dim1 == dim2:
            broadcast_shape.append(dim1)
        elif dim1 == 1:
            broadcast_shape.append(dim2)
        elif dim2 == 1:
            broadcast_shape.append(dim1)
        else:
            # 如果在某一维度上不兼容，则不能广播
            return False, None

    return True, tuple(broadcast_shape)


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

        # assert isinstance(value,jt.Var), "value must be jt.Var"
        # self.value_shape = value.shape
        if not isinstance(slices, tuple):
            slices = (slices,)
        slices = list(slices)
        for i, s in enumerate(slices):
            if isinstance(s, int) and s < 0:
                slices[i] = x.shape[i] + s
        slices = tuple(slices)
        slices_list = list(slices)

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
        def _is_full_slice(s):
            return isinstance(s, slice) and s.start is None and s.stop is None and s.step is None
        has_var_index = any(isinstance(s, jt.Var) for s in slices_list)
        mixable = has_var_index and all(
            isinstance(s, jt.Var) or isinstance(s, int) or _is_full_slice(s)
            for s in slices_list
        )
        if mixable:
            # All-tensor indices broadcast together. Giving each vector its
            # own axis would write a Cartesian product instead of paired entries.
            paired = len(slices_list) > 1 and all(isinstance(j, jt.Var) for j in slices_list)
            ndim_idx = len(slices_list)
            axis_indices = []
            ok = True
            for dim, s in enumerate(slices_list):
                if isinstance(s, jt.Var):
                    if s.ndim > 1:
                        ok = False
                        break
                    idx = s.int32()
                    if idx.ndim == 1 and not paired:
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
            if ok:
                broadcast_shape = axis_indices[0].shape
                for idx in axis_indices[1:]:
                    can, broadcast_shape = can_broadcast_and_shape(broadcast_shape, idx.shape)
                    if not can:
                        ok = False
                        break
            if ok:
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
            value_shape = []
            slices_len = len(slices)
            boardcast_shape = caculate_shape(slices_list[0])
            for ii in range(1, len(slices)):
                dd, boardcast_shape = can_broadcast_and_shape(
                    boardcast_shape, caculate_shape(slices_list[ii])
                )
                if dd is not True:
                    raise ValueError("setitem indices cannot be broadcast")
            value_shape = boardcast_shape
            value_shape += x.shape[slices_len:]
            if value_shape == []:
                value_shape = [1]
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
        slices = list(slices)
        for s in slices:
            if not isinstance(s, jt.Var) and s == Ellipsis:
                slices = (
                    slices[: slices.index(s)]
                    + [slice(None, None, None)] * (x_dim - len(slices) + 1)
                    + slices[slices.index(s) + 1 :]
                )
                break
        slices = tuple(slices)
        self.input_slice = slices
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
