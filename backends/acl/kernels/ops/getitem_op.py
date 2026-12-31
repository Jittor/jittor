from ._attributes import attribute_program, code_program
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import jittor as jt
import numpy as np

from collections import OrderedDict


from ._slices import expand_slices, normalize_indices
from ._code import acl_code as getitem_cmd
from .._soc import kernel_available, soc_name
from ._code import acl_emit, acl_program, canonical_dtype_name

getitem_forward = getitem_cmd
_slice_zero_cache = OrderedDict()
_AXIS_GATHER_PROGRAMS = {}


def _single_axis_gather_spec(x, slices):
    """The verified 310P inference subset, before any new-axis removal."""
    if (not jt.flags.no_grad or not soc_name().startswith("Ascend310P")
            or canonical_dtype_name(x.dtype) not in ("float16", "float32", "complex64")):
        return None
    items = expand_slices(slices, x.ndim)
    if items is None or len(items) != x.ndim:
        return None
    selected = None
    for axis, item in enumerate(items):
        if isinstance(item, jt.Var):
            if (selected is not None or item.ndim != 1 or item.shape[0] <= 0
                    or canonical_dtype_name(item.dtype) not in ("int32", "int64")):
                return None
            selected = (axis, item)
        elif not (isinstance(item, slice) and item.start is None
                  and item.stop is None and item.step is None):
            return None
    if selected is None or any(int(size) <= 0 for size in x.shape):
        return None
    # A mixed-device index keeps the existing path. Reading dispatch placement
    # is metadata only; it does not materialize or inspect any index values.
    from jittor._runtime.dispatch import dispatch_context
    if dispatch_context(x).backend != "acl" or dispatch_context(selected[1]).backend != "acl":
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
    elif x_dtype not in ("float16", "bfloat16", "float32", "int32", "int64", "uint8", "bool", "complex64"):
        return None
    items = expand_slices(slices, x.ndim)
    if items is None or len(items) != x.ndim:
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


_INDEX_PROGRAMS = {}


def _index_program(n_indices):
    prog = _INDEX_PROGRAMS.get(n_indices)
    if prog is None:
        prog = acl_program("Index", 1 + n_indices, 1)
        _INDEX_PROGRAMS[n_indices] = prog
    return prog


def _broadcast_index_shapes(shapes):
    out = []
    max_nd = max(len(s) for s in shapes)
    for k in range(1, max_nd + 1):
        dim_sz = 1
        for s in shapes:
            d = s[-k] if k <= len(s) else 1
            if d != dim_sz:
                if dim_sz == 1:
                    dim_sz = d
                elif d != 1:
                    return None
        out.append(dim_sz)
    return tuple(reversed(out))


def _leading_fancy_index_acl(x, slices):
    """Single-launch aclnnIndex for leading int32/int64 tensor indices under no_grad."""
    if not (getattr(jt.flags, "no_grad", 0) or x.is_stop_grad()) or not kernel_available("Index"):
        return None
    if x.ndim < 1 or x.ndim > 8 or any(int(s) <= 0 for s in x.shape):
        return None
    x_dt = canonical_dtype_name(x.dtype)
    if x_dt not in ("float16", "bfloat16", "float32", "int32", "int64", "uint8", "bool", "complex64"):
        return None
    items = list(slices) if isinstance(slices, tuple) else [slices]
    if not items or len(items) > x.ndim:
        return None
    indices = []
    seen_slice = False
    for item in items:
        if isinstance(item, jt.Var):
            if seen_slice:
                return None
            idt = canonical_dtype_name(item.dtype)
            if idt not in ("int32", "int64") or item.ndim < 1 or item.numel() <= 0:
                return None
            indices.append(item)
        elif item is Ellipsis or (
            isinstance(item, slice)
            and item.start is None and item.stop is None and item.step is None
        ):
            seen_slice = True
        else:
            return None
    if not indices or len(indices) > x.ndim:
        return None
    from jittor._runtime.dispatch import dispatch_context
    if dispatch_context(x).backend != "acl":
        return None
    for idx in indices:
        if dispatch_context(idx).backend != "acl":
            return None
    bcast_shape = _broadcast_index_shapes([tuple(int(s) for s in idx.shape) for idx in indices])
    if bcast_shape is None:
        return None
    out_shape = bcast_shape + tuple(int(s) for s in x.shape[len(indices):])
    if len(out_shape) > 8:
        return None
    x_c = x if x._storage_is_contiguous() else x.contiguous()
    idx_c = [i if i._storage_is_contiguous() else i.contiguous() for i in indices]
    return acl_emit(_index_program(len(idx_c)), [x_c] + idx_c, [x_c.dtype], [out_shape])[0]


def single_axis_gather_acl(x, slices):
    fast_idx = _leading_fancy_index_acl(x, slices)
    if fast_idx is not None:
        return fast_idx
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


def _cached_slice_zero(shape, dtype):
    device_id = int(getattr(jt.flags, "device_id", -1))
    key = (device_id, tuple(shape), _jittor_dtype_name(dtype))
    value = _slice_zero_cache.get(key)
    if value is not None:
        _slice_zero_cache.move_to_end(key)
        return value
    value = jt.zeros(shape, dtype=dtype).stop_grad()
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



_ACL_MAX_SLICE_RANK = 8


def _is_int_index(item):
    return isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_))


def _is_full_slice(item):
    return (isinstance(item, slice) and item.start is None
            and item.stop is None and item.step is None)


class EmptyBasicSliceACL(jt.Function):
    """Differentiable zero-sized basic slice on ACL without emitting >8-D ops."""

    def execute(self, x, output_shape):
        from jittor._core.var import device_scope_like

        self.input_shape = tuple(int(s) for s in x.shape)
        with device_scope_like(x, prefer_reference=True):
            return jt.empty(output_shape, dtype=x.dtype)

    def grad(self, dout):
        from jittor._core.var import device_scope_like

        total = 1
        for size in self.input_shape:
            total *= size
        with device_scope_like(dout, prefer_reference=True):
            if total == 0:
                return jt.empty(self.input_shape, dtype=dout.dtype), None
            # Allocate 1-D zeros and reshape so high-rank zero creation stays <=8-D on CANN.
            return jt.zeros((total,), dtype=dout.dtype).reshape(self.input_shape), None


def _normalize_basic_slice(shape, slices):
    """Normalize a pure basic slice tuple (slice / int / Ellipsis) against ``shape``.

    Returns ``None`` if ``slices`` contains advanced indices (Var/list/bool/tuple),
    otherwise returns ``(begins, ends, steps, out_sizes, squeeze_dims, flips, has_int_last, has_neg_step)``.
    """
    items = list(slices) if isinstance(slices, tuple) else [slices]
    for item in items:
        if item is Ellipsis or _is_int_index(item):
            continue
        if isinstance(item, slice):
            if any(
                part is not None and not _is_int_index(part)
                for part in (item.start, item.stop, item.step)
            ):
                return None
            continue
        return None

    ellipsis_positions = [i for i, item in enumerate(items) if item is Ellipsis]
    if len(ellipsis_positions) > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")

    ndim = len(shape)
    if ellipsis_positions:
        pos = ellipsis_positions[0]
        fill = ndim - (len(items) - 1)
        if fill < 0:
            raise IndexError(
                f"too many indices for tensor of dimension {ndim}"
            )
        items[pos:pos + 1] = [slice(None)] * fill

    if len(items) > ndim:
        raise IndexError(f"too many indices for tensor of dimension {ndim}")
    if len(items) < ndim:
        items.extend([slice(None)] * (ndim - len(items)))

    begins = []
    ends = []
    steps = []
    out_sizes = []
    squeeze_dims = []
    flips = []
    has_int_last = False
    has_neg_step = False

    for dim, item in enumerate(items):
        dim_size = int(shape[dim])
        if _is_int_index(item):
            idx = int(item)
            if idx < 0:
                idx += dim_size
            if idx < 0 or idx >= dim_size:
                raise IndexError(
                    f"index {int(item)} is out of bounds for dimension {dim} with size {dim_size}"
                )
            begins.append(idx)
            ends.append(idx + 1)
            steps.append(1)
            out_sizes.append(1)
            squeeze_dims.append(dim)
            flips.append(False)
            if dim == ndim - 1:
                has_int_last = True
        else:
            raw_start = None if item.start is None else int(item.start)
            raw_stop = None if item.stop is None else int(item.stop)
            raw_step = None if item.step is None else int(item.step)
            if raw_step == 0:
                raise ValueError("slice step cannot be zero")
            start, stop, step = slice(raw_start, raw_stop, raw_step).indices(dim_size)
            count = len(range(start, stop, step))
            if step > 0:
                begins.append(start)
                ends.append(stop)
                steps.append(step)
                out_sizes.append(count)
                flips.append(False)
            else:
                has_neg_step = True
                if count == 0:
                    begins.append(0)
                    ends.append(0)
                    steps.append(1)
                    out_sizes.append(0)
                    flips.append(False)
                else:
                    lo = start + (count - 1) * step
                    hi = start + 1
                    begins.append(lo)
                    ends.append(hi)
                    steps.append(-step)
                    out_sizes.append(count)
                    flips.append(True)

    return begins, ends, steps, out_sizes, squeeze_dims, flips, has_int_last, has_neg_step


def _coalesce_inactive_groups(groups):
    """Merge maximal contiguous runs of untouched logical axes."""
    merged = []
    for g in groups:
        if not g["active"] and merged and not merged[-1]["active"]:
            prev = merged[-1]
            size = prev["size"] * g["size"]
            prev["size"] = size
            prev["begin"] = 0
            prev["end"] = size
            prev["step"] = 1
            prev["out_size"] = size
            prev["flip"] = False
        else:
            merged.append(dict(g))
    return merged


def _plan_slice_stages(shape, begins, ends, steps, out_sizes, flips):
    """Plan <=8-D ACL SliceV2/Flip stages (<=7-D whenever last physical step != 1).

    Each returned stage is a tuple:
      ``(stage_shape, stage_slices, flip_axes, all_unit_step, is_pure_flip)``
    """
    groups = []
    for size, b, e, st, out_sz, fl in zip(shape, begins, ends, steps, out_sizes, flips):
        size = int(size)
        untouched = (b == 0 and e == size and st == 1 and not fl) or (
            size == 1 and out_sz == 1 and not fl
        )
        groups.append({
            "size": size,
            "active": not untouched,
            "begin": 0 if untouched else int(b),
            "end": size if untouched else int(e),
            "step": 1 if untouched else int(st),
            "out_size": size if untouched else int(out_sz),
            "flip": False if untouched else bool(fl),
        })

    stages = []
    groups = _coalesce_inactive_groups(groups)
    while any(g["active"] for g in groups):
        n_groups = len(groups)
        left = next(i for i, g in enumerate(groups) if g["active"])
        best_right = left
        for right in range(left, n_groups):
            has_prefix = left > 0
            has_suffix = right < n_groups - 1
            stage_rank = (1 if has_prefix else 0) + (right - left + 1) + (1 if has_suffix else 0)
            last_step = 1 if has_suffix else groups[right]["step"]
            # GetItemACL.grad appends a trailing unit axis when the last physical axis has step != 1.
            max_rank = _ACL_MAX_SLICE_RANK - 1 if last_step != 1 else _ACL_MAX_SLICE_RANK
            if stage_rank <= max_rank:
                best_right = right
            else:
                break

        right = best_right
        has_prefix = left > 0
        has_suffix = right < n_groups - 1
        stage_shape = []
        stage_slices = []
        flip_axes = []
        all_unit_step = True
        is_pure_flip = True

        if has_prefix:
            prefix = 1
            for g in groups[:left]:
                prefix *= g["size"]
            stage_shape.append(prefix)
            stage_slices.append(slice(0, prefix, 1))

        for g in groups[left:right + 1]:
            axis = len(stage_shape)
            stage_shape.append(g["size"])
            stage_slices.append(slice(g["begin"], g["end"], g["step"]))
            if g["step"] != 1:
                all_unit_step = False
                is_pure_flip = False
            elif g["begin"] != 0 or g["end"] != g["size"]:
                is_pure_flip = False
            if g["flip"]:
                flip_axes.append(axis)

        if has_suffix:
            suffix = 1
            for g in groups[right + 1:]:
                suffix *= g["size"]
            stage_shape.append(suffix)
            stage_slices.append(slice(0, suffix, 1))

        stages.append((
            tuple(stage_shape),
            tuple(stage_slices),
            tuple(flip_axes),
            all_unit_step,
            is_pure_flip,
        ))

        for i in range(left, right + 1):
            out_sz = groups[i]["out_size"]
            groups[i] = {
                "size": out_sz,
                "active": False,
                "begin": 0,
                "end": out_sz,
                "step": 1,
                "out_size": out_sz,
                "flip": False,
            }
        groups = _coalesce_inactive_groups(groups)

    return stages


def high_rank_slice_acl(x, slices):
    """Differentiable staged ACL basic slicing for >8-D, 8-D stepped-tail grad, and negative steps."""
    ndim = len(x.shape)
    if ndim < 8:
        # Fast check: only intercept <8-D if a negative step is present.
        items = slices if isinstance(slices, tuple) else (slices,)
        if not any(isinstance(it, slice) and _is_int_index(it.step) and int(it.step) < 0 for it in items):
            return None

    shape = tuple(int(s) for s in x.shape)
    normalized = _normalize_basic_slice(shape, slices)
    if normalized is None:
        return None
    begins, ends, steps, out_sizes, squeeze_dims, flips, has_int_last, has_neg_step = normalized

    grad_active = not (getattr(jt.flags, "no_grad", 0) or x.is_stop_grad())
    needs_8d_grad_guard = (
        ndim == _ACL_MAX_SLICE_RANK
        and grad_active
        and (steps[-1] != 1 or has_int_last)
    )
    if ndim <= _ACL_MAX_SLICE_RANK and not needs_8d_grad_guard and not has_neg_step:
        return None

    from jittor._core.var import device_scope_like

    squeeze_set = set(squeeze_dims)
    final_shape = tuple(sz for d, sz in enumerate(out_sizes) if d not in squeeze_set)
    with device_scope_like(x, prefer_reference=True):
        if any(sz == 0 for sz in out_sizes) or any(sz == 0 for sz in shape):
            return EmptyBasicSliceACL()(x, final_shape)

        stages = _plan_slice_stages(shape, begins, ends, steps, out_sizes, flips)
        if not stages:
            result = jt.core.ops.clone(x)
            if tuple(int(s) for s in result.shape) != final_shape:
                result = result.reshape(final_shape)
            return result

        cur = x
        for stage_shape, stage_slices, flip_axes, all_unit_step, is_pure_flip in stages:
            if tuple(int(s) for s in cur.shape) != stage_shape:
                cur = cur.reshape(stage_shape)
            if not is_pure_flip:
                if all_unit_step:
                    sliced = basic_slice_acl(cur, stage_slices)
                    cur = sliced if sliced is not None else GetItemACL()(cur, stage_slices)
                else:
                    cur = GetItemACL()(cur, stage_slices)
            if flip_axes:
                from .flip_op import FlipACL
                cur = FlipACL()(cur, list(flip_axes))

        if tuple(int(s) for s in cur.shape) != final_shape:
            cur = cur.reshape(final_shape)
        return cur

def basic_slice_acl(x, slices):
    """Use a native CodeOp gradient for basic, unit-stride slices."""
    if not isinstance(slices, tuple):
        slices = (slices,)
    if not all(
        item is Ellipsis or (isinstance(item, slice) and item.step in (None, 1)) for item in slices
    ):
        return None
    slices = expand_slices(slices, x.ndim)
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

    # A clamped empty range has no addressable source. Neither the slice
    # kernel nor its pad/assignment VJP may dereference an empty descriptor.
    if any(stop <= start for start, stop in zip(begins, ends)):
        return jt.core.ops.getitem(x, slices)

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
    for fill_shape in fill_shapes:
        inputs.append(_cached_slice_zero(fill_shape, x.dtype))
    return acl_emit(program, inputs, [x.dtype], [output_shape])[0]


class ConstantPadNdACL(jt.Function):
    """Pad on ACL and crop the incoming gradient in its own precision."""

    def execute(self, x, amounts, value):
        pads = [int(v) for v in amounts]
        self.input_shape = tuple(int(s) for s in x.shape)
        self.input_dtype = x.dtype
        out_shape = list(self.input_shape)
        self.begins = [0] * len(out_shape)
        for i in range(len(pads) // 2):
            axis = len(out_shape) - 1 - i
            self.begins[axis] = pads[2 * i]
            out_shape[axis] += pads[2 * i] + pads[2 * i + 1]
        program = acl_program(
            "ConstantPadNd", 1, 1, attributes={"pads": pads, "value": float(value)}
        )
        return acl_emit(program, [x], [x.dtype], [out_shape])[0]

    def grad(self, dout):
        # SliceV2 requires identical input and output dtypes. Mixed precision
        # can deliver a half gradient for a float input. Cast only the crop.
        ndim = len(self.input_shape)
        ends = [start + size for start, size in zip(self.begins, self.input_shape)]
        program = acl_program(
            "SliceV2", 1, 1,
            attributes={"begins": self.begins, "ends": ends,
                        "steps": [1] * ndim, "axes": list(range(ndim))},
        )
        cropped = acl_emit(program, [dout.contiguous()], [dout.dtype], [self.input_shape])[0]
        if canonical_dtype_name(dout.dtype) != canonical_dtype_name(self.input_dtype):
            return cropped.cast(self.input_dtype)
        return cropped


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
        cuda_grad_src=[grad_src],
    )
    return program, output_shape, fill_shapes, (None if contiguous_last_axis else "StridedSliceAssignV2")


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
        raise TypeError("getitem does not support shape metadata for {}".format(type(tensors)))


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


class GetItemACL(jt.Function):
    def __init__(self):
        self.type_ = "notype"
        self.empty_index_shape = None

    def stride(self, x, dim):
        stride = 1
        for i in range(dim + 1, len(x.shape)):
            stride *= x.shape[i]
        return stride

    def expand_single_tensor_index(self, x, slices):
        """Lower a vector, scalar integers and full slices to Index coordinates."""
        from jittor._core.var import device_scope_like

        # execute() normalizes negative scalars on the expanded axes first.
        # Leave trailing full slices implicit in both Index and its adjoint.
        end = len(slices)
        while end and _is_full_slice(slices[end - 1]):
            end -= 1
        active = slices[:end]
        axes = [i for i, item in enumerate(active) if isinstance(item, jt.Var)]
        if len(axes) != 1:
            if axes and all(isinstance(i, jt.Var) for i in active):
                if any(_jittor_dtype_name(i.dtype) not in ("int32", "int64", "bool") for i in active):
                    return None
                from jittor._core.shapes import broadcast_shape
                normalized = []
                for dim, item in enumerate(active):
                    if _jittor_dtype_name(item.dtype) == "bool":
                        if item.ndim != 1:
                            return None
                        if item.shape[0] != x.shape[dim]:
                            raise IndexError("boolean index length does not match indexed dimension")
                        pos = item.nonzero()
                        item = pos.reshape((pos.shape[0],))
                    normalized.append(item)
                bshape = broadcast_shape(*(tuple(int(s) for s in item.shape) for item in normalized))
                if bshape is None:
                    raise ValueError("getitem indices cannot be broadcast")
                if 0 in bshape or 0 in x.shape[end:]:
                    self.empty_index_shape = tuple(bshape) + tuple(x.shape[end:])
                    return ()
                return tuple(normalized)
            return None
        axis = axes[0]
        index = active[axis]
        dtype = _jittor_dtype_name(index.dtype)
        if index.ndim != 1 or dtype not in ("int32", "int64", "bool"):
            return None
        if any(i != axis and type(item) is not int and not _is_full_slice(item)
               for i, item in enumerate(active)):
            return None

        self._unique_indices = dtype == "bool"
        if self._unique_indices:
            if index.shape[0] != x.shape[axis]:
                raise IndexError("boolean index length does not match indexed dimension")
            # Nonzero coordinates are unique, so backward can skip accumulation.
            positions = index.nonzero()
            index = positions.reshape((positions.shape[0],))

        shape = [int(index.shape[0]) if i == axis else int(x.shape[i])
                 for i, item in enumerate(active) if type(item) is not int]
        if 0 in shape or 0 in x.shape[end:]:
            self.empty_index_shape = tuple(shape) + tuple(x.shape[end:])
            return ()
        if end == 1:
            return (index,)

        idx_dtype = "int64" if _jittor_dtype_name(index.dtype) in ("int64", "uint64") else "int32"
        indices = []
        out_axis = 0
        with device_scope_like(x, prefer_reference=True):
            for i, item in enumerate(active):
                if type(item) is int:
                    indices.append(jt.full(shape, item, dtype=idx_dtype))
                    continue
                coord = index.cast(idx_dtype) if i == axis else jt.arange(int(x.shape[i])).cast(idx_dtype)
                view = [1] * len(shape)
                view[out_axis] = shape[out_axis]
                indices.append(coord.reshape(view).broadcast(shape))
                out_axis += 1
        return tuple(indices)

    def execute(self, x, slices, return_x=None):
        if isinstance(slices, jt.Var) and _jittor_dtype_name(slices.dtype) == "bool":
            # A boolean mask whose shape only covers the leading dims of x
            # (e.g. a 1-D row mask on a 2-D tensor: x[mask]) is not handled by
            # the MaskedSelect path below, which requires x.shape == mask.shape.
            # Convert it to integer indices along the masked dims and reuse the
            # supported Index gather path (which also has a correct gradient).
            if list(slices.shape) != list(x.shape) and list(slices.shape) == list(
                x.shape[: len(slices.shape)]
            ):
                idx = slices.nonzero()  # [num_true, mask.ndim]
                index_list = tuple(idx[:, i] for i in range(len(slices.shape)))
                return self.execute(x, index_list, return_x)
            # assert False, "not support bool type now"
            if x.shape != slices.shape:
                raise ValueError("getitem mask shape must match input shape")
            output_len = slices.sum().item()
            # output = jt.empty((output_len,),dtype=x.dtype)
            x_len = x.numel()
            output = jt.empty((x_len), dtype=x.dtype)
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
        slices = normalize_indices(slices, x.shape)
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
            from jittor._core.var import _zeros_with_frontend

            self.type_ = "empty_index"
            return _zeros_with_frontend(x, self.empty_index_shape, x.dtype)
        if expanded_indices is not None:
            slices = expanded_indices
        slices_list = list(slices)
        # if not isinstance(slices[0], slice):
        # check slices contains slice type
        contains_slice = False
        for s in slices:
            if not isinstance(s, jt.Var) and (isinstance(s, slice) or s == Ellipsis):
                contains_slice = True
                break
        if not contains_slice:
            indices = []
            output_shape = []
            slices_len = len(slices)
            boardcast_shape = caculate_shape(slices_list[0])
            for ii in range(1, len(slices)):
                dd, boardcast_shape = can_broadcast_and_shape(
                    boardcast_shape, caculate_shape(slices_list[ii])
                )
                if dd is not True:
                    raise ValueError("getitem indices cannot be broadcast")
            output_shape = boardcast_shape
            output_shape += x.shape[slices_len:]
            if output_shape == []:
                output_shape = [1]
            idx_dtype = (
                "int64"
                if any(
                    isinstance(ii, jt.Var) and _jittor_dtype_name(ii.dtype) in ("int64", "uint64")
                    for ii in slices
                )
                else "int32"
            )
            for dim, ii in enumerate(slices):
                index = ii.cast(idx_dtype) if isinstance(ii, jt.Var) else jt.array(ii, dtype=idx_dtype)
                dim_size = int(x.shape[dim])
                dim_size_var = jt.array(dim_size, dtype=idx_dtype)
                neg_bound_var = jt.array(-dim_size, dtype=idx_dtype)
                zero_var = jt.array(0, dtype=idx_dtype)
                index = jt.ternary(index < neg_bound_var, dim_size_var, index)
                index = jt.ternary(index < zero_var, index + dim_size_var, index)
                indices.append(index)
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
        x_dim = len(x.shape)
        if len(slices) < x_dim:
            slices += (slice(None, None, None),) * (x_dim - len(slices))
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
                # stride = self.stride(x, dim) * step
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
            from jittor._core.var import _zeros_with_frontend

            return _zeros_with_frontend(grad_output, self.x_shape, grad_output.dtype), None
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
            from jittor._core.var import device_scope_like

            with device_scope_like(grad_output, prefer_reference=True):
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
                        # stride = self.stride(x, dim) * step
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
            return self.mask.float()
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
        from jittor._core.shapes import broadcast_shape
        bshape = broadcast_shape(*(tuple(int(s) for s in idx.shape) for idx in self.indices))
        flat = None
        stride = row_span
        for dim, idx in enumerate(self.indices):
            stride //= x_shape[dim]
            bidx = idx.broadcast(bshape) if tuple(int(s) for s in idx.shape) != bshape else idx
            term = bidx.reshape(-1) * stride
            flat = term if flat is None else flat + term
        col_idx = flat.reshape(-1, 1).broadcast(rows.shape).contiguous()
        base = jt.zeros((row_span, tail), dtype=grad_output.dtype)
        return base.scatter_add(0, col_idx, rows).reshape(x_shape)
