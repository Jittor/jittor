"""PyTorch ``_foreach_*`` batched tensor operator compatibility.

Provides list/tuple tensor operations matching PyTorch's ``torch._foreach_*``
semantics across CPU and accelerator backends, returning tuples for
out-of-place ops and mutating tensors in place (returning ``None``) for ``*_``
variants.
"""
import numbers as _numbers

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
        torch_mod = compatibility_owner(jt)
        results = [_apply_unary_op(torch_mod, name, t) for t in items]
        for dst, res in zip(items, results):
            dst.copy_(res)
        return None

    _foreach_unary_.__name__ = op_name
    _foreach_unary_.__qualname__ = op_name
    return _foreach_unary_


def _apply_binary_op(torch_mod, name, left, right, alpha=None):
    if name == "add":
        if alpha is not None and alpha != 1:
            return left + right * alpha
        return left + right
    if name == "sub":
        if alpha is not None and alpha != 1:
            return left - right * alpha
        return left - right
    if name == "mul":
        return left * right
    if name == "div":
        return left / right
    if name == "pow":
        if isinstance(left, jt.Var):
            return torch_mod.pow(left, right)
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


def _foreach_add(self, other, *, alpha=1):
    items = _validate_tensor_list(self, "_foreach_add")
    others = _broadcast_other(items, other, "_foreach_add")
    torch_mod = compatibility_owner(jt)
    return tuple(_apply_binary_op(torch_mod, "add", a, b, alpha=alpha)
                 for a, b in zip(items, others))


def _foreach_add_(self, other, *, alpha=1):
    items = _validate_tensor_list(self, "_foreach_add_")
    others = _broadcast_other(items, other, "_foreach_add_")
    torch_mod = compatibility_owner(jt)
    results = [_apply_binary_op(torch_mod, "add", a, b, alpha=alpha)
               for a, b in zip(items, others)]
    for dst, res in zip(items, results):
        dst.copy_(res)
    return None


def _foreach_sub(self, other, *, alpha=1):
    items = _validate_tensor_list(self, "_foreach_sub")
    others = _broadcast_other(items, other, "_foreach_sub")
    torch_mod = compatibility_owner(jt)
    return tuple(_apply_binary_op(torch_mod, "sub", a, b, alpha=alpha)
                 for a, b in zip(items, others))


def _foreach_sub_(self, other, *, alpha=1):
    items = _validate_tensor_list(self, "_foreach_sub_")
    others = _broadcast_other(items, other, "_foreach_sub_")
    torch_mod = compatibility_owner(jt)
    results = [_apply_binary_op(torch_mod, "sub", a, b, alpha=alpha)
               for a, b in zip(items, others)]
    for dst, res in zip(items, results):
        dst.copy_(res)
    return None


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
    torch_mod = compatibility_owner(jt)
    results = [torch_mod.pow(a, b) for a, b in zip(items, exps)]
    for dst, res in zip(items, results):
        dst.copy_(res)
    return None


def _make_binary_foreach(name):
    op_name = "_foreach_" + name

    def _foreach_bin(self, other):
        items = _validate_tensor_list(self, op_name)
        others = _broadcast_other(items, other, op_name)
        torch_mod = compatibility_owner(jt)
        return tuple(_apply_binary_op(torch_mod, name, a, b)
                     for a, b in zip(items, others))

    _foreach_bin.__name__ = op_name
    _foreach_bin.__qualname__ = op_name
    return _foreach_bin


def _make_binary_foreach_inplace(name):
    op_name = "_foreach_" + name + "_"

    def _foreach_bin_(self, other):
        items = _validate_tensor_list(self, op_name)
        others = _broadcast_other(items, other, op_name)
        torch_mod = compatibility_owner(jt)
        results = [_apply_binary_op(torch_mod, name, a, b)
                   for a, b in zip(items, others)]
        for dst, res in zip(items, results):
            dst.copy_(res)
        return None

    _foreach_bin_.__name__ = op_name
    _foreach_bin_.__qualname__ = op_name
    return _foreach_bin_


def _foreach_lerp(self, tensors1, weight):
    items = _validate_tensor_list(self, "_foreach_lerp")
    t1 = _broadcast_other(items, tensors1, "_foreach_lerp")
    w = _broadcast_other(items, weight, "_foreach_lerp")
    torch_mod = compatibility_owner(jt)
    return tuple(torch_mod.lerp(a, b, c) for a, b, c in zip(items, t1, w))


def _foreach_lerp_(self, tensors1, weight):
    items = _validate_tensor_list(self, "_foreach_lerp_")
    t1 = _broadcast_other(items, tensors1, "_foreach_lerp_")
    w = _broadcast_other(items, weight, "_foreach_lerp_")
    torch_mod = compatibility_owner(jt)
    results = [torch_mod.lerp(a, b, c) for a, b, c in zip(items, t1, w)]
    for dst, res in zip(items, results):
        dst.copy_(res)
    return None


def _foreach_addcmul(self, tensor1, tensor2, value=1):
    items = _validate_tensor_list(self, "_foreach_addcmul")
    t1 = _broadcast_other(items, tensor1, "_foreach_addcmul")
    t2 = _broadcast_other(items, tensor2, "_foreach_addcmul")
    vals = _broadcast_other(items, value, "_foreach_addcmul")
    return tuple(a + v * (b * c) for a, b, c, v in zip(items, t1, t2, vals))


def _foreach_addcmul_(self, tensor1, tensor2, value=1):
    items = _validate_tensor_list(self, "_foreach_addcmul_")
    t1 = _broadcast_other(items, tensor1, "_foreach_addcmul_")
    t2 = _broadcast_other(items, tensor2, "_foreach_addcmul_")
    vals = _broadcast_other(items, value, "_foreach_addcmul_")
    results = [a + v * (b * c) for a, b, c, v in zip(items, t1, t2, vals)]
    for dst, res in zip(items, results):
        dst.copy_(res)
    return None


def _foreach_addcdiv(self, tensor1, tensor2, value=1):
    items = _validate_tensor_list(self, "_foreach_addcdiv")
    t1 = _broadcast_other(items, tensor1, "_foreach_addcdiv")
    t2 = _broadcast_other(items, tensor2, "_foreach_addcdiv")
    vals = _broadcast_other(items, value, "_foreach_addcdiv")
    return tuple(a + v * (b / c) for a, b, c, v in zip(items, t1, t2, vals))


def _foreach_addcdiv_(self, tensor1, tensor2, value=1):
    items = _validate_tensor_list(self, "_foreach_addcdiv_")
    t1 = _broadcast_other(items, tensor1, "_foreach_addcdiv_")
    t2 = _broadcast_other(items, tensor2, "_foreach_addcdiv_")
    vals = _broadcast_other(items, value, "_foreach_addcdiv_")
    results = [a + v * (b / c) for a, b, c, v in zip(items, t1, t2, vals)]
    for dst, res in zip(items, results):
        dst.copy_(res)
    return None


_MT_NORM_OP = None
_EAGER_CUDA_NORM = None
_MT_NORM_DTYPES = frozenset(("float32", "float16", "bfloat16", "float64"))


def _foreach_norm(self, ord=2, dtype=None):
    items = _validate_tensor_list(self, "_foreach_norm")
    if not items:
        return ()
    torch_mod = compatibility_owner(jt)
    if (not isinstance(ord, bool) and ord in (1, 2, float("inf"))
            and jt.flags.use_cuda
            and (jt.flags.no_grad or all(not t.requires_grad for t in items))):
        from jittor._core.dtypes import dtype_name as _dtype_name
        req_dt = None
        if dtype is not None:
            req_dt = dtype.name if hasattr(dtype, "name") else _dtype_name(dtype)
        if req_dt is None or req_dt in _MT_NORM_DTYPES:
            global _MT_NORM_OP, _EAGER_CUDA_NORM
            eager = _EAGER_CUDA_NORM
            if eager is None:
                eager = getattr(jt.core, "_try_cuda_eager_clip_grad_norm", False)
                _EAGER_CUDA_NORM = eager
            mt = _MT_NORM_OP
            if mt is None:
                from jittor._runtime.dispatch import backend_op
                mt = backend_op("multi_tensor_l2_norm")
                _MT_NORM_OP = mt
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
                # Only narrow casts must materialize before reduction; widening casts
                # (e.g. f16/bf16 -> f32/f64 or f32 -> f64) are exact in the kernel.
                if req_dt is not None and req_dt != src_dt:
                    widening = (
                        (req_dt == "float64" and src_dt in ("float32", "float16", "bfloat16"))
                        or (req_dt == "float32" and src_dt in ("float16", "bfloat16"))
                    )
                    if not widening:
                        x = t.cast(req_dt)
                elif res_dt == "float64" and not x.is_finished:
                    d = getattr(x, "__dict__", None)
                    widen = d.get("_jt_widen_f64_src") if d else None
                    if widen is not None:
                        orig, saved_ver = widen
                        if (isinstance(orig, jt.Var) and orig.numel() == x.numel()
                                and orig._storage_is_contiguous()
                                and orig.placement_backend != 0
                                and orig._saved_storage_version() == saved_ver
                                and _dtype_name(orig.dtype) in ("float32", "float16", "bfloat16")):
                            x = orig
                if not x._storage_is_contiguous():
                    x = x.contiguous()
                res = None
                if eager:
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
