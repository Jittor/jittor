"""Fast-path plain-Tensor guards for Layer-1 ``__torch_function__`` dispatch."""

import jittor as jt
from ._dispatch_mode import _active_threads

_PLAIN_SCALAR_TYPES = frozenset((int, float, bool, str, type(None)))
_PLAIN_ARG_TYPES = None
_NOT_DISPATCHED = object()


def get_plain_arg_types():
    global _PLAIN_ARG_TYPES
    if _PLAIN_ARG_TYPES is None:
        from .context import get_install_context
        state = get_install_context(jt).state
        plain = {state["Var"], jt.Var, int, float, bool, str, type(None)}
        param = state.get("Parameter")
        if param is not None:
            plain.add(param)
        _PLAIN_ARG_TYPES = frozenset(plain)
    return _PLAIN_ARG_TYPES


def reset_plain_arg_types(tensor_type, param_type=None):
    global _PLAIN_ARG_TYPES
    plain = {tensor_type, jt.Var, int, float, bool, str, type(None)}
    if param_type is not None:
        plain.add(param_type)
    _PLAIN_ARG_TYPES = frozenset(plain)
    return _PLAIN_ARG_TYPES


def is_plain_seq(value):
    return (
        type(value) in (tuple, list)
        and len(value) <= 8
        and all(type(e) in _PLAIN_SCALAR_TYPES for e in value)
    )


def has_non_plain_args(args, kwargs, plain_types):
    n = len(args)
    if not kwargs:
        if n == 1:
            a0 = args[0]
            return type(a0) not in plain_types and not is_plain_seq(a0)
        if n == 2:
            a0, a1 = args
            return (
                (type(a0) not in plain_types and not is_plain_seq(a0))
                or (type(a1) not in plain_types and not is_plain_seq(a1))
            )
    for a in args:
        if type(a) not in plain_types and not is_plain_seq(a):
            return True
    if kwargs:
        for v in kwargs.values():
            if type(v) not in plain_types and not is_plain_seq(v):
                return True
    return False


def maybe_dispatch_unary_tf(public_fn, input, out=None, extra_kwargs=None, op_name=None):
    """Run Layer-1 ``__torch_function__`` (and optional dispatch mode) before metadata reads."""
    plain = _PLAIN_ARG_TYPES
    if plain is None:
        plain = get_plain_arg_types()
    need = type(input) not in plain or (out is not None and type(out) not in plain)
    if not need and not _active_threads:
        return False, _NOT_DISPATCHED
    kw = dict(extra_kwargs) if extra_kwargs else {}
    if out is not None:
        kw["out"] = out
    from .wrapper_subclass import dispatch_torch_function, dispatch_public_op
    if need:
        handled, res = dispatch_torch_function(public_fn, (input,), kw)
        if handled:
            return True, res
    if (_active_threads or need) and op_name is not None and isinstance(input, jt.Var) and (
        out is None or isinstance(out, jt.Var)
    ):
        from ._aten_signatures import SIGNATURES as _ATEN_SIGS
        overloads = _ATEN_SIGS.get(op_name)
        if overloads is not None and (
            "out" not in kw or any(ov == "out" or ov.endswith("_out") for ov in overloads)
        ):
            return dispatch_public_op(op_name, (input,), kw, None)
    return False, _NOT_DISPATCHED


def maybe_dispatch_unary_method(op_name, self):
    """Run Layer-2 ``__torch_dispatch__`` for unary Tensor methods (after Layer-1 TF)."""
    plain = _PLAIN_ARG_TYPES
    if plain is None:
        plain = get_plain_arg_types()
    if not _active_threads and type(self) in plain:
        return False, _NOT_DISPATCHED
    from .wrapper_subclass import dispatch_torch_dispatch
    return dispatch_torch_dispatch(op_name, (self,), {})
