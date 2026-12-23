"""Recognize the adjacent-pair RoPE expression built from stock Tensor ops."""

import sys

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import try_dispatch


def _stamp(value):
    return (value.var_ptr, value._autograd_version())


def _tag(value, stage, *operands):
    # Match only pending expressions with the same holders and write versions.
    attr = "_jt_rope_sin" if stage == "sin" else "_jt_interleaved_rope"
    setattr(value, attr, (stage, _stamp(value), operands, tuple(_stamp(t) for t in operands)))
    return value


def _read_tag(value, stage, tag):
    if tag is not None and tag[0] == stage and not value.is_finished and _stamp(value) == tag[1]:
        if all(_stamp(t) == stamp for t, stamp in zip(tag[2], tag[3])):
            return tag[2]
    return None


def _without_clone(value):
    while not value.is_finished and value._producer_name() == "clone":
        ins = value._inputs()
        if not ins:
            break
        value = ins[0]
    return value


def _without_broadcast(value):
    while value._producer_name() == "broadcast_to":
        parent = value._input(0)
        extra = value.ndim - parent.ndim
        shape = (1,) * extra + tuple(parent.shape)
        strides = (0,) * extra + tuple(parent._storage_strides())
        if (len(shape) != value.ndim
                or any(a not in (1, b) for a, b in zip(shape, value.shape))
                or any(s != (p if a == b else 0)
                       for a, b, p, s in zip(shape, value.shape, strides, value._storage_strides())
                       if b > 1)):
            break
        value = parent
    return value


def _pair_slice(value, lane, unpacked):
    value = _without_clone(_without_broadcast(value))
    if value.is_finished:
        # Materializing either unbind(reshape(x)) or x[..., lane::2] drops
        # its getitem producer. Prove the same lane directly in dense storage.
        parent = value._materialized_storage_base()
        if parent is None:
            return None
        unpacked = False
    elif value._producer_name() == "getitem":
        parent = value._input(0)
    else:
        return None
    shape, strides = tuple(parent.shape), tuple(parent._storage_strides())
    offset = value._storage_offset() - parent._storage_offset()
    if unpacked:
        if (len(shape) < 2 or shape[-1] != 2 or tuple(value.shape) != shape[:-1]
                or tuple(value._storage_strides()) != strides[:-1] or offset != lane * strides[-1]):
            return None
        parent = _without_clone(parent)
        if parent._producer_name() != "reshape":
            return None
        source = parent._input(0)
        if tuple(source.shape) == shape[:-2] + (2 * shape[-2],):
            return source
    elif (shape and shape[-1] == 2 * value.shape[-1]
          and tuple(value.shape[:-1]) == shape[:-1]
          and tuple(value._storage_strides()) == strides[:-1] + (2 * strides[-1],)
          and offset == lane * strides[-1]):
        return parent
    return None


def _pair_product(value, lane, freq_lane):
    if value._producer_op() != "binary.multiply":
        return None
    operands = value._inputs()
    if len(operands) != 2:
        return None
    for data, freq in (operands, operands[::-1]):
        if dtype_name(data.dtype) == "float32" and data._producer_unary() == "float32":
            data = data._input(0)
        source = _pair_slice(data, lane, unpacked=True)
        weights = _pair_slice(freq, freq_lane, unpacked=False)
        if source is not None and weights is not None and weights.dtype == value.dtype:
            return source, weights
    return None


def _pair_rotation(value, lane):
    if value._producer_op() != ("binary.add" if lane else "binary.subtract"):
        return None
    inputs = value._inputs()
    if len(inputs) != 2:
        return None
    first, second = inputs
    if first.dtype != value.dtype or second.dtype != value.dtype:
        return None
    even = _pair_product(first, 0, lane)
    odd = _pair_product(second, 1, 1 - lane)
    if even is None or odd is None or _stamp(even[0]) != _stamp(odd[0]):
        return None
    return (even[0], odd[1], even[1]) if lane else (even[0], even[1], odd[1])


def try_pair_assignment(dst, index, value):
    """Return a fused value or the first half's operands for a pending write."""
    if (not jt.flags.no_grad or jt.flags.amp_reg or dst.placement_backend != 1
            or dst.is_finished or not dst._storage_is_contiguous()
            or not isinstance(value, jt.Var) or not isinstance(index, tuple)
            or len(index) != 2 or index[0] is not Ellipsis or not isinstance(index[1], slice)):
        return None, None
    lane = 0 if index[1].start is None else index[1].start
    shape = tuple(dst.shape)
    if (lane not in (0, 1) or index[1].stop is not None or index[1].step != 2
            or not shape or shape[-1] % 2
            or tuple(value.shape) != shape[:-1] + (shape[-1] // 2,)):
        return None, None
    from jittor._runtime import step_capture

    in_capture = step_capture.active()
    if dst._is_view():
        return None, None
    if not in_capture and (jt.flags.keep_graph != 0 or dst._mem_ptr_now
                           or step_capture.tracing()
                           or getattr(dst, "_torch_data_owner", None) is not None):
        return None, None
    if dst._producer_name() == "empty":
        operands = _pair_rotation(value, lane)
        if operands is not None:
            return None, (lane, tuple(tuple(v._saved_storage_version()) for v in operands))
        return None, None
    saved = getattr(dst, "_jt_pair_assignment", None)
    if saved is None or saved[0] != tuple(dst._saved_storage_version()) or saved[1] == lane:
        return None, None
    operands = _pair_rotation(value, lane)
    if (operands is None or tuple(tuple(v._saved_storage_version()) for v in operands) != saved[2]
            or tuple(operands[0].shape) != shape or operands[0].dtype != dst.dtype):
        return None, None
    fused = try_dispatch("nn.interleaved_rope.inference", *operands, pair_coefficients=True)
    if fused is None:
        return None, None
    if not in_capture:
        # Outside step capture, Write #1 already proved via
        # _try_defer_unaliased_inplace that dst started unallocated, unviewed,
        # unaliased, and unread. Confirm no in-place mutation (version check
        # above), materialization, or new Python reference (view / .data / alias)
        # appeared since Write #1, then rebind dst directly to fused so the dead
        # first-half setitem graph is dropped and _copy_into is a pointer-equal
        # no-op.
        if (dst._producer_name() != "setitem"
                or len(saved) < 4 or sys.getrefcount(dst) >= saved[3]):
            return None, None
        dst._jt_pair_assignment = None
        dst.assign(fused)
    return fused, None


def remember_pair_assignment(dst, tag):
    if tag is not None:
        if dst.is_finished or dst._mem_ptr_now:
            dst._jt_pair_assignment = None
            return
        dst._jt_pair_assignment = (
            tuple(dst._saved_storage_version()), *tag, sys.getrefcount(dst),
        )


_INTERLEAVED_ROTATE_STACK = {}


def _record_interleaved_rotate_stack(out, x):
    orig_x = _without_clone(x)
    entry = (
        tuple(int(d) for d in orig_x.shape),
        int(orig_x.var_ptr),
        orig_x._autograd_version(),
    )
    cur = out
    for _ in range(6):
        if not isinstance(cur, jt.Var) or cur.is_finished:
            break
        vp = int(cur.var_ptr)
        if vp not in _INTERLEAVED_ROTATE_STACK and len(_INTERLEAVED_ROTATE_STACK) >= 256:
            _INTERLEAVED_ROTATE_STACK.pop(next(iter(_INTERLEAVED_ROTATE_STACK)))
        _INTERLEAVED_ROTATE_STACK[vp] = entry
        if cur._producer_name() not in ("clone", "reshape"):
            break
        ins = cur._inputs()
        if not ins:
            break
        cur = ins[0]


def is_interleaved_rotate_of(rot_var, expected_x):
    """Return True if pending ``rot_var`` is ``stack([-x[..., 1::2], x[..., ::2]], -1).reshape(x.shape)``."""
    if not isinstance(rot_var, jt.Var) or rot_var.is_finished:
        return False
    if not isinstance(expected_x, jt.Var):
        return False
    orig_x = _without_clone(expected_x)
    expected_shape = tuple(int(d) for d in orig_x.shape)
    if (tuple(int(d) for d in rot_var.shape) != expected_shape
            or dtype_name(rot_var.dtype) != dtype_name(orig_x.dtype)):
        return False
    x_ptr = int(orig_x.var_ptr)
    x_ver = orig_x._autograd_version()
    cur = rot_var
    seen = set()
    for _ in range(8):
        if not isinstance(cur, jt.Var) or cur.is_finished:
            return False
        vp = int(cur.var_ptr)
        if vp in seen:
            return False
        seen.add(vp)
        entry = _INTERLEAVED_ROTATE_STACK.get(vp)
        if entry is not None and entry == (expected_shape, x_ptr, x_ver):
            return True
        if cur._producer_name() not in ("clone", "reshape"):
            break
        ins = cur._inputs()
        if not ins:
            break
        cur = ins[0]
    return False


def tag_stack(values, dim, out):
    if len(values) != 2 or not all(isinstance(v, jt.Var) for v in values):
        return out
    negative, real = values
    if (dim not in (-1, real.ndim) or not jt.flags.use_cuda or jt.flags.amp_reg
            or _output_requires_grad(negative, real)):
        return out
    negative = _without_clone(negative)
    if negative.is_finished or negative._producer_unary() != "negative":
        return out
    neg_ins = negative._inputs()
    if not neg_ins:
        return out
    imag = _without_clone(neg_ins[0])
    real = _without_clone(real)
    if not real.is_finished and real._producer_name() == "contiguous":
        r_ins = real._inputs()
        if r_ins:
            real = _without_clone(r_ins[0])
    if (real.is_finished or imag.is_finished
            or real._producer_name() != "getitem" or imag._producer_name() != "getitem"):
        return out
    real_ins = real._inputs()
    imag_ins = imag._inputs()
    if not real_ins or not imag_ins:
        return out
    packed = real_ins[0]
    if packed.var_ptr != imag_ins[0].var_ptr:
        return out
    dims = tuple(int(d) for d in packed.shape)
    strides = tuple(int(s) for s in packed._storage_strides())
    offset = int(packed._storage_offset())
    real_st = tuple(int(s) for s in real._storage_strides())
    imag_st = tuple(int(s) for s in imag._storage_strides())
    real_off = int(real._storage_offset())
    imag_off = int(imag._storage_offset())

    # Pattern 1: packed = x.reshape(..., -1, 2); stack([-packed[..., 1], packed[..., 0]], -1)
    if (len(dims) >= 2 and dims[-1] == 2 and dims[-2]
            and tuple(int(d) for d in real.shape) == tuple(int(d) for d in imag.shape) == dims[:-1]
            and real_st == strides[:-1] and imag_st == strides[:-1]
            and real_off == offset and imag_off == offset + strides[-1]):
        unpacked = _without_clone(packed)
        if not unpacked.is_finished and unpacked._producer_name() == "reshape":
            u_ins = unpacked._inputs()
            if u_ins:
                x = u_ins[0]
                if (tuple(int(d) for d in x.shape) == dims[:-2] + (dims[-2] * 2,)
                        and dtype_name(x.dtype) in ("float32", "bfloat16", "float16")):
                    _record_interleaved_rotate_stack(out, x)
                    return _tag(out, "stack", x)

    # Pattern 2: direct strided adjacent-pair slices stack([-x[..., 1::2], x[..., ::2]], -1)
    if (len(dims) >= 1 and dims[-1] >= 2 and dims[-1] % 2 == 0
            and tuple(int(d) for d in real.shape) == tuple(int(d) for d in imag.shape)
                == dims[:-1] + (dims[-1] // 2,)
            and real_st == strides[:-1] + (strides[-1] * 2,)
            and imag_st == strides[:-1] + (strides[-1] * 2,)
            and real_off == offset and imag_off == offset + strides[-1]
            and dtype_name(packed.dtype) in ("float32", "bfloat16", "float16")):
        _record_interleaved_rotate_stack(out, packed)
        return _tag(out, "stack", packed)

    return out


def flatten(input, start_dim=0, end_dim=-1):
    tagged = _read_tag(input, "stack", getattr(input, "_jt_interleaved_rope", None))
    out = jt.flatten(input, start_dim, end_dim)
    if tagged is not None and out.shape == tagged[0].shape:
        return _tag(out, "rotated", *tagged)
    return out


def tag_float(value, out):
    tagged = _read_tag(value, "rotated", getattr(value, "_jt_interleaved_rope", None))
    return _tag(out, "float", *tagged) if tagged is not None else out


def tag_product(rotated, sin, out, tag):
    tagged = _read_tag(rotated, "float", tag)
    if (tagged is not None and isinstance(sin, jt.Var)
            and dtype_name(sin.dtype) == dtype_name(out.dtype) == "float32"):
        # Keep the graph operand when a mutable Python holder is rebound.
        return _tag(out, "sin", tagged[0], sin._alias())
    return out


def _cos_operand(term, x):
    # Binary codegen may permute a transposed input, then restore its axes.
    axes = tuple(term._producer_transpose_axes())
    if axes:
        term = term._input(0)
    if term._producer_op() != "binary.multiply":
        return None
    operands = term._inputs()
    if len(operands) != 2:
        return None
    inverse = tuple(axes.index(i) for i in range(len(axes)))
    for value, cos in (operands, operands[::-1]):
        if axes and dtype_name(x.dtype) != "float32" and value._producer_unary() == "float32":
            value = value._input(0)
        if axes:
            if (tuple(value._producer_transpose_axes()) != inverse
                    or tuple(cos._producer_transpose_axes()) != inverse):
                continue
            value, cos = value._input(0), cos._input(0)
        if value.var_ptr != x.var_ptr and value._producer_unary() == "float32":
            value = value._input(0)
        if value.var_ptr == x.var_ptr:
            return _without_broadcast(cos)
    return None


def sum_operands(cos_term, sin_term, tag):
    tagged = _read_tag(sin_term, "sin", tag)
    if tagged is not None and isinstance(cos_term, jt.Var):
        x, sin = tagged
        if (cos_term.shape == sin_term.shape == x.shape and dtype_name(cos_term.dtype) == "float32"
                and not _output_requires_grad(cos_term, sin_term)):
            cos = _cos_operand(cos_term, x)
            if cos is not None:
                return x, cos, sin
    return None


def tag_sum(out, operands):
    return _tag(out, "sum", *operands)


def fuse(operands):
    if not operands[0].is_finished:
        fused = try_dispatch("nn.rms_norm_interleaved_rope.inference", *operands)
        if fused is not None:
            return fused
    return try_dispatch("nn.interleaved_rope.inference", *operands)


def cast(value, dtype, tag):
    tagged = _read_tag(value, "sum", tag)
    if tagged is not None and dtype_name(tagged[0].dtype) == dtype:
        return fuse(tagged)
    return None
