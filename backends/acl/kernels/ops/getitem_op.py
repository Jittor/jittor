from ._indexing import check_mask_shape, expand_axes, indexed_shape, normalize_indices, single_tensor_axis
from ._attributes import attribute_program, code_program
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like
import jittor as jt
import numpy as np

from collections import OrderedDict


from ._code import acl_code as getitem_cmd
from .._soc import kernel_available, soc_name
from ._code import acl_emit, acl_program, canonical_dtype_name

getitem_forward = getitem_cmd
_slice_zero_cache = OrderedDict()
_AXIS_GATHER_PROGRAMS = {}


def _single_axis_gather_spec(x, slices):
    """The verified 310P inference subset, before any new-axis removal."""
    if (not jt.flags.no_grad or not soc_name().startswith("Ascend310P")
            or canonical_dtype_name(x.dtype) not in ("float16", "float32")):
        return None
    items = slices if isinstance(slices, tuple) else (slices,)
    selected = single_tensor_axis(items, x.ndim, jt.Var)
    if selected is None or any(int(size) <= 0 for size in x.shape):
        return None
    index = selected[1]
    if index.shape[0] <= 0 or canonical_dtype_name(index.dtype) not in ("int32", "int64"):
        return None
    # A mixed-device index keeps the existing path. Reading dispatch placement
    # is metadata only; it does not materialize or inspect any index values.
    from jittor._runtime.dispatch import dispatch_context
    source, target = dispatch_context(x), dispatch_context(index)
    if source.backend != "acl" or (source.backend, source.device_id) != (target.backend, target.device_id):
        return None
    return selected


class GatherV2ACL:
    """Single-axis inference gather with a one-dimensional integer index.

    GatherV2 preserves the existing 310P advanced-index SDK behavior, including
    its known failure to raise CPU-style errors for out-of-range indices.
    Numerical support is validated for legal indices; this adds no bounds
    checking or new gradient contract.
    """

    def __call__(self, x, dim, index):
        if not jt.flags.no_grad:
            raise RuntimeError("ACL single-axis GatherV2 requires no_grad")
        dim = int(dim) % x.ndim
        # Adjust legal negative indices once, as the original Index path does.
        # A modulo would also wrap invalid positive indices and change behavior.
        index = jt.where(index < 0, index + x.shape[dim], index)
        shape = list(x.shape)
        shape[dim] = index.shape[0]
        program = _AXIS_GATHER_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("GatherV2", 2, 1, attributes={"dim": dim})
            _AXIS_GATHER_PROGRAMS[dim] = program
        return acl_emit(program, [x, index], [x.dtype], [tuple(shape)])[0]


def _single_axis_index_select_spec(x, slices):
    """Match x[..., index_1d, ...] (int32/int64/bool) for native IndexSelectACL."""
    if not kernel_available("IndexSelect") or x.ndim <= 1 or x.ndim > 8:
        return None
    if any(int(size) <= 0 for size in x.shape):
        return None
    x_dtype = canonical_dtype_name(x.dtype)
    if not jt.flags.no_grad:
        if x_dtype not in ("float16", "bfloat16", "float32"):
            return None
    elif x_dtype not in ("float16", "bfloat16", "float32", "int32", "int64", "uint8", "bool"):
        return None
    items = list(slices) if isinstance(slices, tuple) else [slices]
    ellipses = [i for i, item in enumerate(items) if item is Ellipsis]
    if len(ellipses) > 1:
        return None
    if ellipses:
        position = ellipses[0]
        fill = x.ndim - len(items) + 1
        if fill < 0:
            return None
        items[position:position + 1] = [slice(None)] * fill
    items.extend([slice(None)] * (x.ndim - len(items)))
    if len(items) != x.ndim:
        return None
    selected = None
    for axis, item in enumerate(items):
        if isinstance(item, jt.Var):
            idtype = canonical_dtype_name(item.dtype)
            if selected is not None or item.ndim != 1 or idtype not in ("int32", "int64", "bool"):
                return None
            selected = (axis, item, idtype)
        elif not (isinstance(item, slice) and item.start is None
                  and item.stop is None and item.step is None):
            return None
    if selected is None:
        return None
    axis, index, idtype = selected
    from jittor._runtime.dispatch import dispatch_context
    if dispatch_context(x).backend != "acl" or dispatch_context(index).backend != "acl":
        return None
    return axis, index, idtype


def single_axis_gather_acl(x, slices):
    selected = _single_axis_gather_spec(x, slices)
    if selected is not None:
        return GatherV2ACL()(x, selected[0], selected[1])
    spec = _single_axis_index_select_spec(x, slices)
    if spec is None:
        return None
    axis, index, idtype = spec
    if idtype == "bool":
        if int(index.shape[0]) != int(x.shape[axis]):
            raise IndexError("boolean index length does not match indexed dimension")
        index = index.nonzero().reshape((-1,))
    else:
        index = jt.where(index < 0, index + int(x.shape[axis]), index)
    if int(index.shape[0]) == 0:
        return None
    from .gather_scatter_op import IndexSelectACL
    return IndexSelectACL()(x, axis, index.int64())


def _cached_slice_zero(shape, x, device_id):
    dtype = x.dtype
    key = (device_id, tuple(shape), _jittor_dtype_name(dtype))
    value = _slice_zero_cache.get(key)
    if value is not None:
        _slice_zero_cache.move_to_end(key)
        return value
    with device_scope_like(x), jt.runtime.scope(keep_graph=0):
        value = jt.zeros(shape, dtype=dtype).stop_grad()
        value.sync(False, False)
    _slice_zero_cache[key] = value
    if len(_slice_zero_cache) > 32:
        _slice_zero_cache.popitem(last=False)
    return value


#: Assembled slice programs by everything they are derived from: the dtype,
#: the input shape and the bounds. A decode step slices the same q/k heads on
#: every layer of every token, and deriving the program again -- a key per
#: attribute dict, sorted and walked value by value, three times over -- cost
#: more than everything else the slice does. Bounded like `_ACL_PROGRAMS`,
#: since a slice tracking a growing cache has a new bound every step.
_SLICE_PROGRAMS = {}
_SLICE_PROGRAM_LIMIT = 4096


def basic_slice_acl(x, slices):
    """Use a native CodeOp gradient for basic, unit-stride slices."""
    if not isinstance(slices, tuple):
        slices = (slices,)
    if not all(
        item is Ellipsis or (isinstance(item, slice) and item.step in (None, 1)) for item in slices
    ):
        return None
    slices = expand_axes(slices, x.ndim)
    if slices is None:
        return None

    shape = tuple(int(size) for size in x.shape)
    begins = []
    ends = []
    for dim, item in enumerate(slices):
        start, stop, _step = item.indices(shape[dim])
        begins.append(start)
        ends.append(stop)

    if all(start == 0 and stop == size
           for start, stop, size in zip(begins, ends, shape)):
        # The independent Torch Tensor overrides clone() to copy storage.
        # A full slice needs the native identity view and its identity gradient.
        return jt.core.ops.clone(x)

    if (
        (getattr(jt.flags, "no_grad", 0) or x.is_stop_grad())
        and x._storage_is_contiguous()
        and x.ndim >= 1
        and 0 <= begins[0] < ends[0] <= shape[0]
        and all(
            start == 0 and stop == size
            for start, stop, size in zip(begins[1:], ends[1:], shape[1:])
        )
    ):
        # Contiguous leading-axis slice in inference/no-grad: return a zero-copy
        # storage-offset view instead of launching an aclnnSlice copy kernel.
        return jt.core.ops.getitem(x, (slice(begins[0], ends[0]),))

    dtype = canonical_dtype_name(x.dtype)
    key = (dtype, shape, tuple(begins), tuple(ends))
    entry = _SLICE_PROGRAMS.get(key)
    if entry is None:
        entry = _build_slice_program(shape, begins, ends, dtype)
        if len(_SLICE_PROGRAMS) >= _SLICE_PROGRAM_LIMIT:
            _SLICE_PROGRAMS.clear()
        _SLICE_PROGRAMS[key] = entry
    program, output_shape, fill_shapes, required_kernel = entry
    # Capability belongs to this invocation's SoC, not the shape-only program
    # cache. A program cached on another device cannot grant kernel support.
    if required_kernel and not kernel_available(required_kernel):
        return None
    inputs = [x]
    if fill_shapes:
        _, device_id = jt.core.dispatch_context([x])
        inputs.extend(_cached_slice_zero(fill_shape, x, device_id)
                      for fill_shape in fill_shapes)
    return acl_emit(program, inputs, [x.dtype], [output_shape])[0]


_CONSTANT_PAD_PROGRAMS = {}


class ConstantPadNdACL:
    """Single-kernel aclnnConstantPadNd with SliceV2 backward."""

    def __call__(self, x, amounts, value):
        pads = [int(v) for v in amounts]
        out_shape = list(int(s) for s in x.shape)
        num_pairs = len(pads) // 2
        for i in range(num_pairs):
            axis = len(out_shape) - 1 - i
            out_shape[axis] += pads[2 * i] + pads[2 * i + 1]
        no_grad = bool(getattr(jt.flags, "no_grad", 0))
        val_f = float(value)
        key = (tuple(int(s) for s in x.shape), tuple(pads), val_f, no_grad)
        program = _CONSTANT_PAD_PROGRAMS.get(key)
        if program is None:
            if no_grad:
                program = acl_program(
                    "ConstantPadNd",
                    1,
                    1,
                    attributes={"pads": pads, "value": val_f},
                )
            else:
                begins = [0] * len(out_shape)
                ends = list(out_shape)
                for i in range(num_pairs):
                    axis = len(out_shape) - 1 - i
                    begins[axis] = pads[2 * i]
                    ends[axis] = pads[2 * i] + int(x.shape[axis])
                steps = [1] * len(out_shape)
                axes = list(range(len(out_shape)))
                grad_src = code_program(
                    [
                        '\n// aclop\nSliceV2OpRunner op;\nop.add(dout, true);\nop.add(out0, false);\nop.jt_name = "constant_pad_nd_grad";\n',
                        attribute_program(
                            "SliceV2",
                            {"begins": begins, "ends": ends, "steps": steps, "axes": axes},
                            variable="op",
                        ),
                        "\nop.run();\n",
                    ]
                )
                program = acl_program(
                    "ConstantPadNd",
                    1,
                    1,
                    attributes={"pads": pads, "value": val_f},
                    extra_data={
                        "multi_grad_read_inputs_mask": 0,
                        "multi_grad_read_outputs_mask": 0,
                    },
                    multi_grad_src=grad_src,
                )
            if len(_CONSTANT_PAD_PROGRAMS) >= 256:
                _CONSTANT_PAD_PROGRAMS.clear()
            _CONSTANT_PAD_PROGRAMS[key] = program
        return acl_emit(program, [x], [x.dtype], [out_shape])[0]


def _build_slice_program(shape, begins, ends, dtype):
    """The program, output shape and gradient zero-fills one slice needs."""
    steps = [1] * len(shape)
    axes = list(range(len(shape)))
    output_shape = [max(0, stop - start) for start, stop in zip(begins, ends)]

    forward_attr = code_program(
        [
            '\n    op.jt_name = "slicev2";\n    ',
            attribute_program(
                "SliceV2",
                {
                    "begins": list(begins),
                    "ends": list(ends),
                    "steps": list(steps),
                    "axes": list(axes),
                },
                variable="op",
            ),
            "\n    ",
        ]
    )

    use_constant_pad = (
        dtype in ("float16", "bfloat16", "float32")
        and len(shape) <= 8
        and all(sz > 0 for sz in output_shape)
        and kernel_available("ConstantPadNd")
    )
    fill_shapes = []
    if use_constant_pad:
        pads = []
        for b, e, sz in zip(reversed(begins), reversed(ends), reversed(shape)):
            pads.append(int(b))
            pads.append(int(sz - e))
        grad_src = code_program(
            [
                '\n// aclop\nConstantPadNdOpRunner op;\nop.add(dout, true);\nop.add(out0, false);\nop.jt_name = "constant_pad_slice_grad";\n',
                attribute_program(
                    "ConstantPadNd",
                    {"pads": pads, "value": 0.0},
                    variable="op",
                ),
                "\nop.run();\n",
            ]
        )
        program = acl_program(
            "SliceV2",
            1,
            1,
            attr_code=forward_attr,
            extra_data={
                "multi_grad_read_inputs_mask": 0,
                "multi_grad_read_outputs_mask": 0,
            },
            multi_grad_src=grad_src,
        )
        return program, output_shape, fill_shapes, "ConstantPadNd"

    contiguous_last_axis = (
        dtype in ("float16", "bfloat16", "float32")
        and all(
            begin == 0 and end == size
            for begin, end, size in zip(begins[:-1], ends[:-1], shape[:-1])
        )
        and output_shape[-1] > 0
    )
    if contiguous_last_axis:
        before = begins[-1]
        after = shape[-1] - ends[-1]
        concat_inputs = []
        fill_shape = list(output_shape)
        if before:
            fill_shape[-1] = before
            fill_shapes.append(list(fill_shape))
            concat_inputs.append("in1")
        concat_inputs.append("dout")
        if after:
            fill_shape[-1] = after
            fill_shapes.append(list(fill_shape))
            concat_inputs.append("in{}".format(len(fill_shapes)))
        grad_inputs = "\n".join("op.add({}, true);".format(name) for name in concat_inputs)
        grad_src = code_program(
            [
                "\n// aclop\nConcatOpRunner op;\n",
                grad_inputs,
                '\nop.add(out0, false);\nop.jt_name = "contiguous_slice_grad";\n',
                attribute_program(
                    "Concat",
                    {"tensorNum": len(concat_inputs), "dim": len(output_shape) - 1},
                    variable="op",
                ),
                "\nop.run();\n",
            ]
        )
    else:
        grad_src = code_program(
            [
                '\n// aclop\nStridedSliceAssignV2OpRunner op;\nop.add(dout, true);\nop.add(out0, false);\nop.jt_name = "stridedsliceassignv2_grad";\n',
                attribute_program(
                    "StridedSliceAssignV2",
                    {
                        "begins": list(begins),
                        "ends": list(ends),
                        "steps": list(steps),
                        "axes": list(axes),
                    },
                    variable="op",
                ),
                "\nop.run();\n",
            ]
        )
    program = acl_program(
        "SliceV2",
        1 + len(fill_shapes),
        1,
        attr_code=forward_attr,
        # The StridedSliceAssignV2 adjoint uses only dout and the bounds.
        # The concat path still needs the explicitly constructed zero inputs.
        extra_data=None if contiguous_last_axis else {"grad_uses_only_dout": 1},
        cuda_grad_src=[grad_src],
    )
    return program, output_shape, fill_shapes, (None if contiguous_last_axis else "StridedSliceAssignV2")


class GetItemACL(jt.Function):
    def __init__(self):
        self.type_ = "notype"
        self.empty_index_shape = None

    def expand_single_tensor_index(self, x, slices):
        """Lower x[..., index, ...] with otherwise-full slices to Index."""
        selected = single_tensor_axis(slices, x.ndim, jt.Var)
        if selected is None:
            return None
        tensor_dim, tensor_index = selected
        dtype = _jittor_dtype_name(tensor_index.dtype)
        if dtype not in ("int32", "int64", "bool"):
            return None
        self._unique_indices = dtype == "bool"
        if self._unique_indices:
            check_mask_shape(tensor_index, x.shape, tensor_dim)
            # Nonzero yields unique coordinates. Repeated integer indices
            # still require scatter-accumulate in backward.
            tensor_index = tensor_index.nonzero().reshape((-1,))

        output_shape = list(x.shape)
        output_shape[tensor_dim] = int(tensor_index.shape[0])
        if output_shape[tensor_dim] == 0:
            # Nothing selected: there is no gather to lower, and CANN's Index
            # rejects a zero-length index.
            self.empty_index_shape = tuple(output_shape)
            return ()
        if tensor_dim == 0:
            # Index consumes a prefix directly. Leave trailing axes implicit.
            return (tensor_index,)
        indices = []
        for dim, size in enumerate(output_shape):
            index = tensor_index if dim == tensor_dim else jt.arange(int(x.shape[dim]))
            view_shape = [1] * x.ndim
            view_shape[dim] = int(size)
            indices.append(index.reshape(view_shape).broadcast(output_shape))
        return tuple(indices)

    def execute(self, x, slices, return_x=None):
        if isinstance(slices, jt.Var) and _jittor_dtype_name(slices.dtype) == "bool":
            # A boolean mask whose shape only covers the leading dims of x
            # (e.g. a 1-D row mask on a 2-D tensor: x[mask]) is not handled by
            # the MaskedSelect path below, which requires x.shape == mask.shape.
            # Convert it to integer indices along the masked dims and reuse the
            # supported Index gather path (which also has a correct gradient).
            check_mask_shape(slices, x.shape)
            if 0 < slices.ndim < x.ndim:
                idx = slices.nonzero()
                return self.execute(x, tuple(idx[:, i] for i in range(slices.ndim)), return_x)
            self.x_shape = x.shape
            output_len = int(slices.int32().sum().item())
            if not output_len:
                self.type_ = "empty_index"
                return jt.empty((0,), dtype=x.dtype)
            x_len = x.numel()
            output = jt.empty((x_len,), dtype=x.dtype)
            outputs = [output]
            inputs = [x, slices]
            self.mask = slices
            self.type_ = "mask"
            attr_code = f"""
            op.jt_name = "maskedselect";
            """
            result = getitem_cmd(
                "MaskedSelect", inputs=inputs, outputs=outputs, attr_code=attr_code
            )[0]
            result = result[:output_len]
            result.sync()
            return result
        self.x_shape = x.shape
        if not isinstance(slices, tuple):
            slices = (slices,)
        slices = list(normalize_indices(x.shape, slices))
        for i, s in enumerate(slices):
            if isinstance(s, list):
                # A Python list inside a tuple is an advanced index, including
                # x[[rows], ...]. Lower it through the same device-side Index
                # path as a tensor index, rather than treating it as a slice.
                if not all(isinstance(v, (int, np.integer)) for v in s):
                    raise TypeError("ACL getitem list indices must contain integers")
                slices[i] = jt.array(s, dtype="int32")
        slices = tuple(slices)
        expanded_indices = self.expand_single_tensor_index(x, slices)
        if self.empty_index_shape is not None:
            self.type_ = "empty_index"
            return jt.empty(self.empty_index_shape, dtype=x.dtype)
        if expanded_indices is not None:
            slices = expanded_indices
        contains_slice = any(isinstance(s, slice) for s in slices)
        if not contains_slice:
            indices = []
            output_shape = indexed_shape(x.shape, slices, "getitem")
            for dim, ii in enumerate(slices):
                index = ii if isinstance(ii, jt.Var) else jt.Var(ii)
                index = jt.ternary(index < 0, index + x.shape[dim], index)
                indices.append(index.int32())
            if (
                isinstance(slices[0], jt.Var)
                or isinstance(slices[0], int)
                or isinstance(slices[0], list)
                or isinstance(slices[0], tuple)
            ):
                self.indices = indices
                inputs = [x] + indices
                attr_code = f"""
                op.jt_name = "index";
                """
                self.type_ = "index"
                result = getitem_cmd(
                    "Index",
                    inputs=inputs,
                    output_dtypes=[x.dtype],
                    output_shapes=[output_shape],
                    attr_code=attr_code,
                )[0]
                return result
        if not contains_slice:
            raise TypeError("getitem expects at least one slice index")
        slices = expand_axes(slices, x.ndim)
        inputs = [x]
        sizes = []
        begins = []
        ends = []
        steps = []
        dims = []
        squeeze_dims = []

        if len(slices):
            for dim, s in enumerate(slices):
                if isinstance(s, int):
                    s = slice(s, s + 1, 1)
                    squeeze_dims.append(dim)
                if isinstance(s, jt.Var):
                    raise NotImplementedError("ACL getitem does not support Var slice indices")
                start, stop, step = s.indices(x.size(dim))
                size = (stop - start - 1) // step + 1

                sizes.append(size)

                steps.append(step)
                begins.append(start)
                ends.append(stop)
                dims.append(dim)
        else:
            sizes = [1]
            steps = [1]
        self.type_ = "slicev2"
        # for backward
        self.begins = begins
        self.ends = ends
        self.steps = steps
        self.dims = dims

        self.slices = slices
        attr_code = attribute_program(
            "SliceV2",
            {
                "begins": begins,
                "ends": ends,
                "steps": steps,
                "axes": dims,
            },
        )
        result = getitem_forward(
            "SliceV2",
            inputs,
            output_dtypes=[x.dtype],
            output_shapes=[jt.empty(sizes).shape],
            attr_code=attr_code,
        )[0]
        self.squeeze_dims = squeeze_dims
        for dim in squeeze_dims[::-1]:
            result = jt.squeeze(result, dim)
        return result

    def grad(self, grad_output):
        if self.type_ == "empty_index":
            return jt.zeros(self.x_shape, dtype=grad_output.dtype), None
        if self.type_ == "index":
            indices = self.indices
            if not kernel_available("IndexPutImplAccumulate"):
                return self._grad_index_composite(grad_output), None
            # The C++ runner zeroes the output itself (aclrtMemsetAsync) then
            # scatter-accumulates grad_output at the indices. Previously the base
            # was an externally-created jt.zeros passed as a write-only output;
            # its zero-fill was an untracked dependency, so it could run after
            # the accumulate or reuse a stale buffer -> wrong, run-order-dependent
            # gradients (a trailing .sync() did not fix it).
            inputs = [grad_output] + indices
            accum_flag = "false" if getattr(self, "_unique_indices", False) else "true"
            attr_code = f"""
            op.accumulate = {accum_flag};
            op.jt_name = "indexputimplaccumulate";
            """
            outputs = [jt.empty(self.x_shape, dtype=grad_output.dtype)]
            result = getitem_cmd(
                "IndexPutImplAccumulate", inputs=inputs, outputs=outputs, attr_code=attr_code
            )[0]
            return result, None
        elif self.type_ == "slicev2":
            begins = self.begins
            ends = self.ends
            steps = self.steps
            dims = self.dims
            slices = self.slices
            # 注意前向的维数可能会被压缩，所以这里要还原
            for dim in self.squeeze_dims:
                grad_output = jt.unsqueeze(grad_output, dim)
            if not kernel_available("StridedSliceAssignV2"):
                # 310P 缺 StridedSliceAssignV2：零基座 + IndexPutImpl 组合散射
                from .setitem_op import SetItemACL

                base = jt.zeros(self.x_shape, dtype=grad_output.dtype)
                return SetItemACL()(base, slices, grad_output), None
            # 适配华为奇怪的要求，最后一个维度的step必须是1
            expand_dim = False
            if isinstance(slices[-1], slice):
                if slices[-1].step is not None and slices[-1].step != 1:
                    slices = slices + (slice(None, None, None),)
                    expand_dim = True
            elif isinstance(slices[-1], int):
                # 注意最后一个维度是数字
                slices = list(slices)
                slices[-1] = slice(slices[-1], slices[-1] + 1, 1)
                slices = tuple(slices)
                slices = slices + (slice(None, None, None),)
                expand_dim = True
            else:
                raise NotImplementedError("ACL getitem slice form is not supported")
                # x = x.unsqueeze(-1)
            if expand_dim:
                grad_output = grad_output.unsqueeze(-1)
                self.x_shape = self.x_shape + (1,)
                sizes = []
                begins = []
                ends = []
                steps = []
                dims = []
                for dim, s in enumerate(slices):
                    if isinstance(s, int):
                        s = slice(s, s + 1, 1)
                        # squeeze_dims.append(dim)
                    if isinstance(s, jt.Var):
                        raise NotImplementedError("ACL getitem backward does not support Var slices")
                    start, stop, step = s.indices(self.x_shape[dim])
                    size = (stop - start - 1) // step + 1

                    sizes.append(size)
                    steps.append(step)
                    begins.append(start)
                    ends.append(stop)
                    dims.append(dim)
                if not sizes:
                    sizes = [1]
                    steps = [1]
            attr_code = code_program(
                [
                    '\n            op.jt_name = "stridedsliceassignv2_grad";\n            ',
                    attribute_program(
                        "StridedSliceAssignV2",
                        {
                            "begins": list(begins),
                            "ends": list(ends),
                            "steps": list(steps),
                            "axes": list(dims),
                        },
                        variable="op",
                    ),
                    "\n            ",
                ]
            )
            inputs = [grad_output]
            outputs = [jt.empty(self.x_shape, dtype=grad_output.dtype)]
            result = getitem_cmd(
                "StridedSliceAssignV2", inputs=inputs, outputs=outputs, attr_code=attr_code
            )[0]
            if expand_dim:
                result = result.squeeze(-1)
            return result, None
        elif self.type_ == "mask":
            # MaskedSelect packs elements in row-major order. Its adjoint
            # scatters each incoming derivative back to the selected location.
            from .setitem_op import SetItemACL
            base = jt.zeros(self.x_shape, dtype=grad_output.dtype)
            return SetItemACL()(base, self.mask, grad_output.contiguous()), None
        else:
            raise NotImplementedError(f"ACL getitem backward does not support {self.type_!r} gradients")

    def _grad_index_composite(self, grad_output):
        """Fancy-index backward for SoCs where ``IndexPutImplAccumulate`` is
        absent or broken (Ascend310P): fold the indexed dims into flat row ids
        and ``scatter_add`` grad rows into a zero base."""
        x_shape = [int(size) for size in self.x_shape]
        k = len(self.indices)
        tail = 1
        for size in x_shape[k:]:
            tail *= size
        row_span = 1
        for size in x_shape[:k]:
            row_span *= size
        rows = grad_output.reshape(-1, tail)
        flat = None
        stride = row_span
        for dim, idx in enumerate(self.indices):
            stride //= x_shape[dim]
            term = idx.reshape(-1) * stride
            flat = term if flat is None else flat + term
        col_idx = flat.reshape(-1, 1).broadcast(rows.shape).contiguous()
        base = jt.zeros((row_span, tail), dtype=grad_output.dtype)
        return base.scatter_add(0, col_idx, rows).reshape(x_shape)
