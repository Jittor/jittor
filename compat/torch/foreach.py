"""PyTorch ``_foreach_*`` batched tensor operator compatibility.

Provides list/tuple tensor operations matching PyTorch's ``torch._foreach_*``
semantics across CPU and accelerator backends, returning tuples for
out-of-place ops and mutating tensors in place (returning ``None``) for ``*_``
variants.
"""
import numbers as _numbers
from functools import wraps as _wraps

import jittor as jt
from .tensor_state import compatibility_owner


def _validate_tensor_list(tensors, op_name):
    if not isinstance(tensors, (list, tuple)):
        raise TypeError("%s requires a list or tuple of Tensors" % op_name)
    return list(tensors)


def _broadcast_other(tensors, other, op_name):
    if isinstance(other, (list, tuple)):
        if len(other) != len(tensors):
            raise RuntimeError(
                "%s: tensor list length %d does not match second operand length %d"
                % (op_name, len(tensors), len(other))
            )
        return list(other)
    if isinstance(other, (_numbers.Number, jt.Var)):
        return [other] * len(tensors)
    raise TypeError("%s: unsupported second operand type %s" % (op_name, type(other).__name__))


def _plain_scalar(value):
    return type(value) is float or (type(value) is int and -(1 << 63) <= value < (1 << 63))


def _can_stream(torch_mod, items, columns):
    """Prove that no write can affect a subsequent read, without materializing."""
    tensor = torch_mod.Tensor
    if (tensor.__torch_function__ is not torch_mod._C._disabled_torch_function_impl
            or jt.core._state_capture_active() or jt.core.graph_capture_active()):
        return False
    no_grad = jt.flags.no_grad
    written = set()
    written_ptrs = set()
    floats = (torch_mod.float32, torch_mod.float16, torch_mod.bfloat16, torch_mod.float64)
    # Only a scale/weight can be scalar for ternary operations. Sending
    # unsupported combinations through the staged path keeps errors atomic.
    scalar_index = len(columns)
    for row in zip(items, *columns):
        dst = row[0]
        for index, t in enumerate(row):
            if type(t) is not tensor:
                if index and index == scalar_index and _plain_scalar(t):
                    continue
                return False
            # Unlike _saved_storage_version(), this also declines unfinished
            # tensors, ForeignAllocator (including DLPack) and exposed storage.
            # The second field is shared even by distinct detached holders.
            version = t._step_guarded_storage_version()
            if not version or version[1] in written or t._is_view():
                return False
            # Replacing .data can give two independent tokens the same
            # allocation. Check only resolved layouts (see guard above).
            ptr = t._mem_ptr_now
            if not ptr or ptr in written_ptrs or t._storage_offset():
                return False
            state = t.__dict__
            if state and (len(state) != 1 or "_jittor_torch_ext_mutable" not in state):
                return False
            if not no_grad and not t.is_stop_grad():
                return False
            if not index:
                token = version[1]
                dst_ptr = ptr
                dtype = dst.dtype
                if dtype not in floats or not dst._storage_is_contiguous():
                    return False
            elif (t.dtype != dtype or t.shape != dst.shape
                  or t.placement_backend != dst.placement_backend or t.device_id != dst.device_id):
                return False
        # Same-index self use is safe. Check repetitions and later readers
        # against all earlier writes, including a broadcast tensor operand.
        written.add(token)
        written_ptrs.add(dst_ptr)
    return True


_STREAMABLE = frozenset(("add", "sub", "mul", "div", "neg", "abs", "addcmul", "lerp"))


def _staged_results(torch_mod, name, items, columns, alpha):
    # Select the operation once per list. In particular, a staged operation
    # must not flush each lazy result separately.
    if not columns:
        return [_apply_unary_op(torch_mod, name, t) for t in items]
    if name == "pow":
        # For plain tensors, scalar ** uses the same Torch _tensor_pow
        # (including square/cube rules) without entering a frontend per row.
        tensor = torch_mod.Tensor
        power = torch_mod.pow
        return [x ** y if type(x) is tensor and _plain_scalar(y) else power(x, y)
                for x, y in zip(items, columns[0])]
    if name in ("maximum", "minimum"):
        return list(map(getattr(torch_mod, name), items, columns[0]))
    if name in ("clamp_min", "clamp_max"):
        clamp = torch_mod.clamp
        if name == "clamp_min":
            return [clamp(x, min=y) for x, y in zip(items, columns[0])]
        return [clamp(x, max=y) for x, y in zip(items, columns[0])]
    if name == "add" and _plain_scalar(alpha):
        if alpha == 1:
            return [a + b for a, b in zip(items, columns[0])]
        return [a + b * alpha for a, b in zip(items, columns[0])]
    if name == "addcdiv":
        return [a + v * (b / c) for a, b, c, v in zip(items, *columns)]
    if name == "addcmul":
        return [a + v * (b * c) for a, b, c, v in zip(items, *columns)]
    if name == "lerp":
        return list(map(torch_mod.lerp, items, *columns))
    return [_apply_binary_op(torch_mod, name, a, b, alpha=alpha)
            for a, b in zip(items, columns[0])]


def _backward_inputs(name, items, columns):
    """Save only values a derivative can read after the writes."""
    if name in ("add", "sub", "neg", "floor", "ceil", "round", "trunc", "frac", "sign"):
        return items, columns
    groups = (items, *columns)
    if not any(isinstance(t, jt.Var) and t.requires_grad for group in groups for t in group):
        return items, columns

    tokens = set()
    pointers = set()
    for t in items:
        if isinstance(t, jt.Var):
            tokens.add(t._saved_storage_version()[1])
            if t._mem_ptr_now:
                pointers.add(t._mem_ptr_now)
                if t.is_finished and t._storage_offset():
                    pointers.add(t._mem_ptr_now - t._storage_offset() * t.element_size())

    saved = {}

    def snapshot(t):
        if not isinstance(t, jt.Var):
            return t
        key = id(t)
        if key in saved:
            return saved[key]
        version = t._step_guarded_storage_version()
        # Foreign imports, exposed storage and unresolved layouts have no
        # reliable token. A .data replacement can also share physical bytes
        # with another token, including at an offset within that allocation.
        if (not version or version[1] in tokens or t._mem_ptr_now in pointers
                or t._mem_ptr_now - t._storage_offset() * t.element_size() in pointers):
            saved[key] = t.clone()
            return saved[key]
        return t

    result = [list(group) for group in groups]
    for i, row in enumerate(zip(*groups)):
        grad = [isinstance(t, jt.Var) and t.requires_grad for t in row]
        if not any(grad):
            continue
        if name == "mul":
            needed = (grad[1], grad[0])
        elif name == "div":
            needed = (grad[1], True)
        elif name in ("addcmul", "addcdiv"):
            needed = (False, grad[2] or grad[3], grad[1] or grad[3] or
                      (name == "addcdiv" and grad[2]), grad[1] or grad[2])
        elif name == "lerp":
            needed = (grad[2], grad[2], grad[0] or grad[1])
        else:
            needed = (True,) * len(row)
        for group, t, need in zip(result, row, needed):
            if need:
                group[i] = snapshot(t)
    return result[0], result[1:]


def _check_operand_types(torch_mod, name, items, columns):
    if name == "sub":
        for a, b in zip(items, columns[0]):
            if ((isinstance(a, jt.Var) and a.dtype is torch_mod.bool) or isinstance(b, bool)
                    or (isinstance(b, jt.Var) and b.dtype is torch_mod.bool)):
                raise RuntimeError("Subtraction with bool tensors is not supported")
    elif name == "addcdiv":
        for b, c in zip(*columns[:2]):
            if (isinstance(b, jt.Var) and isinstance(c, jt.Var)
                    and not b.dtype.is_floating_point and not b.dtype.is_complex
                    and not c.dtype.is_floating_point and not c.dtype.is_complex):
                raise RuntimeError("Integer division with addcdiv is not supported")


def _staged_inplace(torch_mod, name, items, columns, alpha):
    tensor = torch_mod.Tensor
    _check_operand_types(torch_mod, name, items, columns)
    sources = items
    if not jt.flags.no_grad:
        for dst in items:
            if isinstance(dst, jt.Var):
                dst._check_inplace_autograd()
        sources, columns = _backward_inputs(name, items, columns)

    results = _staged_results(torch_mod, name, sources, columns, alpha)
    # Validate all writes before the first copy. A completed result already
    # captured its reads, even for independently imported DLPack slices.
    # Dispatch has already run. Parameter and Buffer inherit Tensor's
    # write constraints even though only plain tensors may stream.
    pending = False
    for dst, res in zip(items, results):
        if not isinstance(dst, tensor):
            if not hasattr(dst, "copy_"):
                raise TypeError("expected Tensor in destination list")
            continue
        if isinstance(res, tensor):
            if dst.shape != res.shape:
                raise RuntimeError("in-place result shape does not match destination shape")
            source_dtype, target_dtype = res.dtype, dst.dtype
            if source_dtype != target_dtype and not torch_mod.can_cast(source_dtype, target_dtype):
                raise RuntimeError("result type can't be cast to the destination type")
            if not dst._is_meta and not dst._storage_is_contiguous():
                dst._validate_copy_from(res if source_dtype == target_dtype else res.to(target_dtype))
            pending = pending or not res.is_finished
    for group in columns:
        for dst, arg in zip(items, group):
            if (isinstance(arg, tensor) and isinstance(dst, tensor)
                    and (arg.placement_backend != dst.placement_backend or arg.device_id != dst.device_id)
                    and not (dst.placement_backend == 1 and arg.placement_backend == 0 and arg.ndim == 0)
                    and arg.device != dst.device):
                raise RuntimeError("foreach operands must be on the same device")
    if pending and any(isinstance(t, tensor) and (t.is_finished or t._is_view())
                       and not t._step_guarded_storage_version() and not t._is_meta
                       for t in items):
        jt.sync(results, False, False)
    if pending and jt.flags.no_grad and (name == "addcdiv" or
            (name in ("add", "sub") and _plain_scalar(alpha) and alpha != 1)):
        # The whole list of right-hand sides is staged. Use the same ordered
        # storage write as Tensor.addcdiv_ where possible. copy_ alone would
        # first materialize each lazy result for the fast CUDA copy.
        from .installers.tensor.method_api import _copy_detached_storage
        for dst, res in zip(items, results):
            if (type(dst) is tensor and type(res) is tensor and dst.placement_backend == 1
                    and not dst._is_view() and not res.is_finished
                    and _copy_detached_storage(dst, res)):
                continue
            dst.copy_(res)
        return
    for dst, res in zip(items, results):
        dst.copy_(res)


def _foreach_inplace(name, items, *columns, alpha=1):
    torch_mod = compatibility_owner(jt)
    # A floating alpha is invalid for integral destinations even when
    # its value is 1.0 and the arithmetic would skip scaling.
    if name in ("add", "sub") and isinstance(alpha, float):
        for dst in items:
            if isinstance(dst, torch_mod.Tensor):
                dtype = dst.dtype
                if not dtype.is_floating_point and not dtype.is_complex:
                    raise RuntimeError("For integral input tensors, alpha must not be a floating point number.")
    if name in ("add", "sub") and type(alpha) is int and alpha != 1:
        for rhs in columns[0]:
            if type(rhs) is int and not -(1 << 63) <= rhs * alpha < (1 << 63):
                raise OverflowError("scaled scalar is outside the signed 64-bit range")
    # Let the staged graph order scaled updates. A fused CUDA alpha can
    # round differently from the product followed by addition/subtraction.
    if (name not in _STREAMABLE or not _plain_scalar(alpha) or alpha != 1
            or not _can_stream(torch_mod, items, columns)):
        return _staged_inplace(torch_mod, name, items, columns, alpha)

    rows = zip(items, *columns)
    if name == "add":
        for dst, rhs in rows:
            dst.add_(rhs)
    elif name == "sub":
        for dst, rhs in rows:
            dst.sub_(rhs)
    elif name == "mul":
        for dst, rhs in rows:
            dst.mul_(rhs)
    elif name == "div":
        for dst, rhs in rows:
            dst.div_(rhs)
    elif name == "neg":
        for dst in items:
            dst.mul_(-1)
    elif name == "addcmul":
        for dst, b, c, value in rows:
            dst.addcmul_(b, c, value=value)
    elif name == "lerp":
        for dst, end, weight in rows:
            dst.lerp_(end, weight)
    elif name == "abs":
        # Tensor.abs_ can rebind the holder and leave aliases behind.
        for dst in items:
            result = torch_mod.abs(dst)
            if not result.is_finished:
                result.sync(False, False)
            dst.copy_(result)
            del result


def _apply_unary_op(torch_mod, name, tensor):
    if name == "abs":
        return torch_mod.abs(tensor)
    if name == "acos":
        return torch_mod.acos(tensor)
    if name == "asin":
        return torch_mod.asin(tensor)
    if name == "atan":
        return torch_mod.atan(tensor)
    if name == "ceil":
        return torch_mod.ceil(tensor)
    if name == "cos":
        return torch_mod.cos(tensor)
    if name == "cosh":
        return torch_mod.cosh(tensor)
    if name == "erf":
        return torch_mod.erf(tensor)
    if name == "erfc":
        return 1.0 - torch_mod.erf(tensor)
    if name == "exp":
        return torch_mod.exp(tensor)
    if name == "expm1":
        return torch_mod.expm1(tensor)
    if name == "floor":
        return torch_mod.floor(tensor)
    if name == "frac":
        return tensor - torch_mod.trunc(tensor)
    if name == "lgamma":
        return torch_mod.lgamma(tensor)
    if name == "log":
        return torch_mod.log(tensor)
    if name == "log10":
        return torch_mod.log10(tensor)
    if name == "log1p":
        return torch_mod.log1p(tensor)
    if name == "log2":
        return torch_mod.log2(tensor)
    if name == "neg":
        return -tensor
    if name == "reciprocal":
        return torch_mod.reciprocal(tensor)
    if name == "round":
        return torch_mod.round(tensor)
    if name == "sigmoid":
        return torch_mod.sigmoid(tensor)
    if name == "sign":
        return torch_mod.sign(tensor)
    if name == "sin":
        return torch_mod.sin(tensor)
    if name == "sinh":
        return torch_mod.sinh(tensor)
    if name == "sqrt":
        return torch_mod.sqrt(tensor)
    if name == "tan":
        return torch_mod.tan(tensor)
    if name == "tanh":
        return torch_mod.tanh(tensor)
    if name == "trunc":
        return torch_mod.trunc(tensor)
    raise NotImplementedError("_foreach_%s is not supported" % name)


def _make_unary_foreach(name):
    op_name = "_foreach_" + name

    def _foreach_unary(tensors):
        items = _validate_tensor_list(tensors, op_name)
        torch_mod = compatibility_owner(jt)
        return tuple(_apply_unary_op(torch_mod, name, t) for t in items)

    _foreach_unary.__name__ = op_name
    _foreach_unary.__qualname__ = op_name
    return _foreach_unary


def _make_unary_foreach_inplace(name):
    op_name = "_foreach_" + name + "_"

    def _foreach_unary_(tensors):
        items = _validate_tensor_list(tensors, op_name)
        return _foreach_inplace(name, items)

    _foreach_unary_.__name__ = op_name
    _foreach_unary_.__qualname__ = op_name
    return _foreach_unary_


def _apply_binary_op(torch_mod, name, left, right, alpha=None):
    if name == "add":
        return left + right * alpha if (alpha is not None and alpha != 1) else left + right
    if name == "sub":
        return left - right * alpha if (alpha is not None and alpha != 1) else left - right
    if name == "mul":
        return left * right
    if name == "div":
        return left / right
    if name == "pow":
        return torch_mod.pow(left, right)
    if name == "maximum":
        return torch_mod.maximum(left, right)
    if name == "minimum":
        return torch_mod.minimum(left, right)
    if name == "clamp_min":
        return torch_mod.clamp(left, min=right)
    if name == "clamp_max":
        return torch_mod.clamp(left, max=right)
    raise NotImplementedError("_foreach_%s is not supported" % name)


_UNSET = object()

def _is_scalar_arg(v):
    return isinstance(v, _numbers.Number) or (isinstance(v, jt.Var) and v.ndim == 0 and not v.requires_grad)

def _unpack_scalar_tensor(op_name, items, t):
    if t.ndim != 1:
        raise RuntimeError("Expected packed scalar Tensor to be of dimension 1. Got %d instead." % t.ndim)
    if t.shape[0] != len(items):
        raise RuntimeError("%s: length mismatch (%d vs %d)" % (op_name, len(items), t.shape[0]))
    return [t[i] for i in range(len(items))]

def _resolve_binary_operand(op_name, other, scalar, scalars, alpha=_UNSET, allow_alpha=False):
    if (other is not _UNSET) + (scalar is not _UNSET) + (scalars is not _UNSET) != 1:
        raise TypeError("%s() requires exactly one of other, scalar, or scalars" % op_name)
    if scalar is not _UNSET:
        if allow_alpha and alpha is not _UNSET:
            raise TypeError("%s() does not accept 'alpha' with 'scalar'" % op_name)
        if not _is_scalar_arg(scalar):
            raise TypeError("%s(): 'scalar' must be a number or detached 0-D Tensor" % op_name)
        return scalar, 1
    if scalars is not _UNSET:
        if allow_alpha and alpha is not _UNSET:
            raise TypeError("%s() does not accept 'alpha' with 'scalars'" % op_name)
        if not isinstance(scalars, (list, tuple)) or not all(isinstance(v, _numbers.Number) for v in scalars):
            raise TypeError("%s(): 'scalars' must be a list or tuple of numbers" % op_name)
        return scalars, 1
    return other, (1 if alpha is _UNSET else alpha)

def _resolve_ternary_scale(op_name, items, args, value, scalars):
    if len(args) > 1 or bool(args) + (value is not _UNSET) + (scalars is not _UNSET) > 1:
        raise TypeError("%s() received invalid scale arguments" % op_name)
    if args:
        return _unpack_scalar_tensor(op_name, items, args[0]) if isinstance(args[0], jt.Var) else _broadcast_other(items, args[0], op_name)
    if scalars is not _UNSET:
        if isinstance(scalars, jt.Var):
            return _unpack_scalar_tensor(op_name, items, scalars)
        if not isinstance(scalars, (list, tuple)) or not all(isinstance(v, _numbers.Number) for v in scalars):
            raise TypeError("%s(): 'scalars' must be numbers or a 1-D Tensor" % op_name)
        return _broadcast_other(items, scalars, op_name)
    if value is _UNSET:
        return [1] * len(items)
    if not _is_scalar_arg(value):
        raise TypeError("%s(): 'value' must be a number or detached 0-D Tensor" % op_name)
    return [value] * len(items)

def _resolve_lerp_weight(op_name, items, weight, weights):
    if (weight is not _UNSET) == (weights is not _UNSET):
        raise TypeError("%s() requires exactly one of 'weight' or 'weights'" % op_name)
    if weights is not _UNSET:
        if not isinstance(weights, (list, tuple)) or not all(isinstance(v, jt.Var) for v in weights):
            raise TypeError("%s(): 'weights' must be a list or tuple of Tensors" % op_name)
        return _broadcast_other(items, weights, op_name)
    return _broadcast_other(items, weight, op_name)


def _foreach_add(self, other=_UNSET, *, alpha=_UNSET, scalar=_UNSET, scalars=_UNSET):
    items = _validate_tensor_list(self, "_foreach_add")
    other, alpha = _resolve_binary_operand("_foreach_add", other, scalar, scalars, alpha, True)
    others = _broadcast_other(items, other, "_foreach_add")
    torch_mod = compatibility_owner(jt)
    return tuple(_apply_binary_op(torch_mod, "add", a, b, alpha=alpha) for a, b in zip(items, others))


def _foreach_add_(self, other=_UNSET, *, alpha=_UNSET, scalar=_UNSET, scalars=_UNSET):
    items = _validate_tensor_list(self, "_foreach_add_")
    other, alpha = _resolve_binary_operand("_foreach_add_", other, scalar, scalars, alpha, allow_alpha=True)
    others = _broadcast_other(items, other, "_foreach_add_")
    # Reciprocal updates must stage both reads. For a pair of plain CUDA
    # FP32 tensors the two sums are identical, so both copies can consume
    # the same snapshot. Keep independent expressions for autograd.
    if (len(items) == 2 and items[0] is others[1] and items[1] is others[0]
            and _plain_scalar(alpha) and alpha == 1 and jt.flags.no_grad):
        a, b = items
        mod = compatibility_owner(jt)
        if (type(a) is type(b) is mod.Tensor
                and a.placement_backend == b.placement_backend == 1
                and a.device_id == b.device_id and a.shape == b.shape
                and a.dtype is b.dtype is mod.float32
                and a._storage_is_contiguous() and b._storage_is_contiguous()
                and not a._is_view() and not b._is_view()
                and a._step_guarded_storage_version() and b._step_guarded_storage_version()
                and a._mem_ptr_now != b._mem_ptr_now
                and not a._storage_offset() and not b._storage_offset()
                and a.__torch_function__ is b.__torch_function__ is mod._C._disabled_torch_function_impl
                and not jt.core._state_capture_active() and not jt.core.graph_capture_active()):
            result = a + b
            a.copy_(result)
            b.copy_(result)
            return None
    return _foreach_inplace("add", items, others, alpha=alpha)


def _foreach_sub(self, other=_UNSET, *, alpha=_UNSET, scalar=_UNSET, scalars=_UNSET):
    items = _validate_tensor_list(self, "_foreach_sub")
    other, alpha = _resolve_binary_operand("_foreach_sub", other, scalar, scalars, alpha, True)
    others = _broadcast_other(items, other, "_foreach_sub")
    torch_mod = compatibility_owner(jt)
    return tuple(_apply_binary_op(torch_mod, "sub", a, b, alpha=alpha) for a, b in zip(items, others))


def _foreach_sub_(self, other=_UNSET, *, alpha=_UNSET, scalar=_UNSET, scalars=_UNSET):
    items = _validate_tensor_list(self, "_foreach_sub_")
    other, alpha = _resolve_binary_operand("_foreach_sub_", other, scalar, scalars, alpha, allow_alpha=True)
    others = _broadcast_other(items, other, "_foreach_sub_")
    return _foreach_inplace("sub", items, others, alpha=alpha)


def _foreach_pow(self, exponent):
    torch_mod = compatibility_owner(jt)
    if isinstance(self, (list, tuple)):
        items = _validate_tensor_list(self, "_foreach_pow")
        exps = _broadcast_other(items, exponent, "_foreach_pow")
        return tuple(torch_mod.pow(a, b) for a, b in zip(items, exps))
    # Scalar base with tensor-list exponent: torch._foreach_pow(scalar, list_of_tensors)
    exps = _validate_tensor_list(exponent, "_foreach_pow")
    return tuple(torch_mod.pow(self, b) for b in exps)


def _foreach_pow_(self, exponent):
    items = _validate_tensor_list(self, "_foreach_pow_")
    exps = _broadcast_other(items, exponent, "_foreach_pow_")
    return _foreach_inplace("pow", items, exps)


def _make_binary_foreach(name):
    op_name = "_foreach_" + name

    def _foreach_bin(self, other=_UNSET, *, scalar=_UNSET, scalars=_UNSET):
        items = _validate_tensor_list(self, op_name)
        other, _ = _resolve_binary_operand(op_name, other, scalar, scalars)
        others = _broadcast_other(items, other, op_name)
        torch_mod = compatibility_owner(jt)
        return tuple(_apply_binary_op(torch_mod, name, a, b) for a, b in zip(items, others))

    _foreach_bin.__name__ = op_name
    _foreach_bin.__qualname__ = op_name
    return _foreach_bin


def _make_binary_foreach_inplace(name):
    op_name = "_foreach_" + name + "_"

    def _foreach_bin_(self, other=_UNSET, *, scalar=_UNSET, scalars=_UNSET):
        items = _validate_tensor_list(self, op_name)
        other, _ = _resolve_binary_operand(op_name, other, scalar, scalars)
        others = _broadcast_other(items, other, op_name)
        return _foreach_inplace(name, items, others)

    _foreach_bin_.__name__ = op_name
    _foreach_bin_.__qualname__ = op_name
    return _foreach_bin_


def _foreach_lerp(self, tensors1, weight=_UNSET, *, weights=_UNSET):
    items = _validate_tensor_list(self, "_foreach_lerp")
    t1 = _broadcast_other(items, tensors1, "_foreach_lerp")
    w = _resolve_lerp_weight("_foreach_lerp", items, weight, weights)
    torch_mod = compatibility_owner(jt)
    return tuple(torch_mod.lerp(a, b, c) for a, b, c in zip(items, t1, w))


def _foreach_lerp_(self, tensors1, weight=_UNSET, *, weights=_UNSET):
    items = _validate_tensor_list(self, "_foreach_lerp_")
    t1 = _broadcast_other(items, tensors1, "_foreach_lerp_")
    w = _resolve_lerp_weight("_foreach_lerp_", items, weight, weights)
    return _foreach_inplace("lerp", items, t1, w)


def _foreach_addcmul(self, tensor1, tensor2, *args, value=_UNSET, scalars=_UNSET):
    items = _validate_tensor_list(self, "_foreach_addcmul")
    t1 = _broadcast_other(items, tensor1, "_foreach_addcmul")
    t2 = _broadcast_other(items, tensor2, "_foreach_addcmul")
    vals = _resolve_ternary_scale("_foreach_addcmul", items, args, value, scalars)
    return tuple(a + v * (b * c) for a, b, c, v in zip(items, t1, t2, vals))

def _foreach_addcmul_(self, tensor1, tensor2, *args, value=_UNSET, scalars=_UNSET):
    items = _validate_tensor_list(self, "_foreach_addcmul_")
    t1 = _broadcast_other(items, tensor1, "_foreach_addcmul_")
    t2 = _broadcast_other(items, tensor2, "_foreach_addcmul_")
    vals = _resolve_ternary_scale("_foreach_addcmul_", items, args, value, scalars)
    return _foreach_inplace("addcmul", items, t1, t2, vals)

def _foreach_addcdiv(self, tensor1, tensor2, *args, value=_UNSET, scalars=_UNSET):
    items = _validate_tensor_list(self, "_foreach_addcdiv")
    t1 = _broadcast_other(items, tensor1, "_foreach_addcdiv")
    t2 = _broadcast_other(items, tensor2, "_foreach_addcdiv")
    vals = _resolve_ternary_scale("_foreach_addcdiv", items, args, value, scalars)
    return tuple(a + v * (b / c) for a, b, c, v in zip(items, t1, t2, vals))

def _foreach_addcdiv_(self, tensor1, tensor2, *args, value=_UNSET, scalars=_UNSET):
    items = _validate_tensor_list(self, "_foreach_addcdiv_")
    t1 = _broadcast_other(items, tensor1, "_foreach_addcdiv_")
    t2 = _broadcast_other(items, tensor2, "_foreach_addcdiv_")
    vals = _resolve_ternary_scale("_foreach_addcdiv_", items, args, value, scalars)
    return _foreach_inplace("addcdiv", items, t1, t2, vals)


_MT_NORM_OP = None
_EAGER_NORM = None
_MT_NORM_DTYPES = frozenset(("float32", "float16", "bfloat16", "float64"))

_FOREACH_NORM_SAFE_CONVERT = {
    ("float16", "float16"), ("float16", "float32"), ("float16", "float64"),
    ("bfloat16", "bfloat16"), ("bfloat16", "float32"), ("bfloat16", "float64"),
    ("float32", "float32"), ("float32", "float64"),
    ("float64", "float64"),
}


def _foreach_norm(self, ord=2, dtype=None):
    items = _validate_tensor_list(self, "_foreach_norm")
    if not items:
        raise RuntimeError("Tensor list must have at least one tensor.")
    torch_mod = compatibility_owner(jt)
    from jittor._core.dtypes import dtype_name as _dtype_name
    req_dt = None
    if dtype is not None:
        req_dt = dtype.name if hasattr(dtype, "name") else _dtype_name(dtype)
    if isinstance(ord, bool) or not isinstance(ord, _numbers.Real):
        raise RuntimeError("_foreach_norm expects ord to be integer or float")
    for t in items:
        if not isinstance(t, jt.Var):
            raise TypeError("_foreach_norm expects a list of Tensors")
        src_dt = _dtype_name(t.dtype)
        if src_dt not in _MT_NORM_DTYPES and not src_dt.startswith("complex"):
            raise RuntimeError("_foreach_norm expects floating point or complex tensors")
        if req_dt is not None and src_dt in _MT_NORM_DTYPES and req_dt not in _MT_NORM_DTYPES:
            raise RuntimeError("_foreach_norm expects a real floating point dtype for real inputs")
        if t.numel() == 0 and (ord < 0 or ord == float("inf")):
            raise RuntimeError(
                f"_foreach_norm cannot compute the {ord} norm on an empty tensor "
                "because the operation does not have an identity"
            )
        if req_dt is not None:
            if src_dt in _MT_NORM_DTYPES and req_dt in _MT_NORM_DTYPES:
                if (src_dt, req_dt) not in _FOREACH_NORM_SAFE_CONVERT:
                    raise RuntimeError(
                        f"_foreach_norm: the dtype of the input ({src_dt}) should be "
                        f"convertible without narrowing to the specified dtype ({req_dt})"
                    )
    if (not isinstance(ord, bool) and ord in (1, 2, float("inf"))
            and jt.flags.use_cuda
            and (jt.flags.no_grad or all(not t.requires_grad for t in items))):
        if req_dt is None or req_dt in _MT_NORM_DTYPES:
            from jittor.linalg.norms import resolve_widen_f64_source
            global _MT_NORM_OP, _EAGER_NORM
            eager = _EAGER_NORM
            if eager is None:
                eager = getattr(jt.core, "_try_eager_clip_grad_norm", False)
                _EAGER_NORM = eager
            mt = _MT_NORM_OP
            if mt is None:
                from jittor._runtime.dispatch import backend_op
                mt = backend_op("multi_tensor_l2_norm")
                _MT_NORM_OP = mt
            is_rocm = bool(jt.compiler.has_rocm)
            out = []
            take_sqrt = (ord == 2)
            order = float(ord)
            fast_ok = True
            for t in items:
                if (not isinstance(t, jt.Var) or t.placement_backend == 0
                        or getattr(t, "_is_meta", False)):
                    fast_ok = False
                    break
                src_dt = _dtype_name(t.dtype)
                if src_dt not in _MT_NORM_DTYPES:
                    fast_ok = False
                    break
                res_dt = req_dt if req_dt is not None else src_dt
                if t.numel() == 0:
                    res = torch_mod.zeros((), dtype=dtype if dtype is not None else t.dtype, device=t.device)
                    out.append(res)
                    continue
                x = t
                if req_dt is None and res_dt == "float64":
                    x = resolve_widen_f64_source(x)
                elif is_rocm and req_dt is not None and req_dt != src_dt:
                    # ROCm multi_tensor_l2_norm enables narrow FP16/BF16 rounding
                    # whenever an input tensor is FP16/BF16; upcast first so
                    # explicit float32/float64 requests keep full precision.
                    x = x.cast(req_dt)
                if not x._storage_is_contiguous():
                    x = x.contiguous()
                res = None
                if eager and not is_rocm:
                    res_pair = eager([x], 0.0, -2.0 if res_dt == "float64" else -1.0, type(t), order)
                    if res_pair is not None:
                        res = res_pair[0]
                if res is None:
                    res = mt([x], res_dt == "float64", take_sqrt, order)
                if res is None:
                    fast_ok = False
                    break
                if res_dt in ("float16", "bfloat16"):
                    res = res.cast(res_dt)
                out.append(res)
            if fast_ok:
                return tuple(out)
    out = []
    for t in items:
        x = t.to(dtype) if dtype is not None else t
        if hasattr(torch_mod, "linalg") and hasattr(torch_mod.linalg, "vector_norm"):
            out.append(torch_mod.linalg.vector_norm(x.reshape(-1), ord=ord))
        else:
            out.append(torch_mod.norm(x, p=ord))
    return tuple(out)


def _foreach_copy_(self, src, non_blocking=False):
    items = _validate_tensor_list(self, "_foreach_copy_")
    srcs = _broadcast_other(items, src, "_foreach_copy_")
    for dst, s in zip(items, srcs):
        dst.copy_(s, non_blocking=non_blocking)
    return None


_UNARY_NAMES = (
    "abs", "acos", "asin", "atan", "ceil", "cos", "cosh", "erf", "erfc",
    "exp", "expm1", "floor", "frac", "lgamma", "log", "log10", "log1p",
    "log2", "neg", "reciprocal", "round", "sigmoid", "sign", "sin", "sinh",
    "sqrt", "tan", "tanh", "trunc",
)

_SIMPLE_BINARY_NAMES = (
    "mul", "div", "maximum", "minimum", "clamp_min", "clamp_max",
)

FOREACH_OPS = {
    "_foreach_add": _foreach_add,
    "_foreach_add_": _foreach_add_,
    "_foreach_sub": _foreach_sub,
    "_foreach_sub_": _foreach_sub_,
    "_foreach_pow": _foreach_pow,
    "_foreach_pow_": _foreach_pow_,
    "_foreach_lerp": _foreach_lerp,
    "_foreach_lerp_": _foreach_lerp_,
    "_foreach_addcmul": _foreach_addcmul,
    "_foreach_addcmul_": _foreach_addcmul_,
    "_foreach_addcdiv": _foreach_addcdiv,
    "_foreach_addcdiv_": _foreach_addcdiv_,
    "_foreach_norm": _foreach_norm,
    "_foreach_copy_": _foreach_copy_,
}

for _name in _UNARY_NAMES:
    FOREACH_OPS["_foreach_" + _name] = _make_unary_foreach(_name)
    FOREACH_OPS["_foreach_" + _name + "_"] = _make_unary_foreach_inplace(_name)

for _name in _SIMPLE_BINARY_NAMES:
    FOREACH_OPS["_foreach_" + _name] = _make_binary_foreach(_name)
    FOREACH_OPS["_foreach_" + _name + "_"] = _make_binary_foreach_inplace(_name)


def _with_torch_function(fn):
    # Preserve the public callable, argument containers and keyword spelling.
    # Exact frontend tensors and Python scalars have no custom dispatch.
    @_wraps(fn)
    def public(*args, **kwargs):
        tensor = compatibility_owner(jt).Tensor
        for arg in ((*args, *kwargs.values()) if kwargs else args):
            kind = type(arg)
            if kind is list or kind is tuple:
                for value in arg:
                    if type(value) is not tensor and type(value) not in (int, float, bool):
                        break
                else:
                    continue
            elif kind is tensor or kind in (int, float, bool, type(None)):
                continue
            from .wrapper_subclass import dispatch_torch_function
            handled, result = dispatch_torch_function(public, args, kwargs)
            if handled:
                return result
            break
        return fn(*args, **kwargs)
    return public


FOREACH_OPS = {name: _with_torch_function(fn) for name, fn in FOREACH_OPS.items()}
