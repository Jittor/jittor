"""Thread-local Python dispatch modes shared by the Torch frontend and ATen."""
from contextlib import contextmanager
import threading

import jittor as jt


class _ModeState(threading.local):
    def __init__(self):
        self.stack = []
        # Context membership survives the temporary pop during redispatch.
        self.entered = []


_state = _ModeState()
# A cheap negative test for Python entry points. Only the current thread's
# stack may supply a handler, even when another thread has an active mode.
_active_threads = set()


def _get_current_dispatch_mode():
    stack = _state.stack
    return stack[-1] if stack else None


def _get_current_dispatch_mode_stack():
    return _state.stack.copy()


def _len_torch_dispatch_stack():
    return len(_state.stack)


def any_torch_dispatch_mode_on_stack():
    return bool(_state.stack)


def is_in_torch_dispatch_mode(include_infra_modes=True):
    if include_infra_modes:
        return bool(_state.entered)
    return any(not mode.is_infra_mode() for mode in _state.entered)


def _push_mode(mode):
    if not _state.stack:
        jt.core._set_torch_dispatch_mode_active(True)
        _active_threads.add(threading.get_ident())
    _state.stack.append(mode)


def _pop_mode():
    if not _state.stack:
        raise RuntimeError("trying to pop from empty mode stack")
    mode = _state.stack.pop()
    if not _state.stack:
        _active_threads.discard(threading.get_ident())
        jt.core._set_torch_dispatch_mode_active(False)
    return mode


@contextmanager
def _pop_mode_temporarily():
    mode = _pop_mode()
    try:
        yield mode
    finally:
        _push_mode(mode)


@contextmanager
def _disable_current_modes():
    modes = [_pop_mode() for _ in range(len(_state.stack))]
    try:
        yield modes
    finally:
        for mode in reversed(modes):
            _push_mode(mode)


class TorchDispatchMode:
    """Intercept Torch operations, redispatching to the next outer mode."""

    @classmethod
    def is_infra_mode(cls):
        return False

    def __enter__(self):
        _push_mode(self)
        _state.entered.append(self)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        _pop_mode()
        _state.entered.pop()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        raise NotImplementedError


class BaseTorchDispatchMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def _contains_raw_var(obj, raw_var_type):
    if type(obj) is raw_var_type:
        return True
    if type(obj) is tuple or type(obj) is list:
        for item in obj:
            if _contains_raw_var(item, raw_var_type):
                return True
    return False


def _wrap_raw_jt_var(obj, tensor_cls):
    """Wrap a raw ``jittor_core.Var`` as ``tensor_cls`` without calling ``Tensor.requires_grad`` on it."""
    import jittor as jt
    from .frontend import tensor_frontend
    from .tensor_state import set_requires_grad_raw

    raw_rg = bool(obj.requires_grad)
    with tensor_frontend(tensor_cls, like=obj):
        if raw_rg and not jt.flags.no_grad:
            value = jt.Var.view(obj, obj.shape)
        else:
            value = jt.Var.detach(obj)
            set_requires_grad_raw(jt, value, raw_rg)
    return value


def _wrap_raw_vars_for_dispatch(args, kwargs, tensor_cls):
    """Wrap raw ``jt.Var`` leaves in args/kwargs so modes only see ``torch.Tensor``."""
    import jittor as jt

    raw_var_type = jt.Var
    has_raw = any(_contains_raw_var(a, raw_var_type) for a in args)
    if not has_raw and kwargs:
        has_raw = any(_contains_raw_var(v, raw_var_type) for v in kwargs.values())
    if not has_raw:
        return args, kwargs, None

    by_orig = {}
    pairs = {}

    def _convert(obj):
        t = type(obj)
        if t is raw_var_type:
            key = id(obj)
            wrapped = by_orig.get(key)
            if wrapped is None:
                wrapped = _wrap_raw_jt_var(obj, tensor_cls)
                by_orig[key] = wrapped
                pairs[id(wrapped)] = (obj, wrapped)
            return wrapped
        if t is tuple:
            return tuple(_convert(x) for x in obj)
        if t is list:
            return [_convert(x) for x in obj]
        return obj

    new_args = tuple(_convert(a) for a in args)
    new_kwargs = {k: _convert(v) for k, v in kwargs.items()} if kwargs else kwargs
    return new_args, new_kwargs, pairs


def _sync_single_raw_target(orig, wrapped):
    if orig is wrapped:
        return
    if orig.is_finished and hasattr(orig, "_copy_into"):
        orig._copy_into(wrapped)
    else:
        orig.update(wrapped)


def _sync_wrapped_raw_targets(aten_op, pairs, args, kwargs):
    """Propagate in-place or ``out=`` writes on wrapped raw ``jt.Var`` back to originals."""
    if not pairs:
        return
    base = aten_op.__name__.split(".")[0]
    if base.endswith("_") and args:
        entry = pairs.get(id(args[0]))
        if entry is not None:
            _sync_single_raw_target(entry[0], entry[1])
    if kwargs and "out" in kwargs:
        out_val = kwargs["out"]
        if isinstance(out_val, (tuple, list)):
            for item in out_val:
                entry = pairs.get(id(item))
                if entry is not None:
                    _sync_single_raw_target(entry[0], entry[1])
        else:
            entry = pairs.get(id(out_val))
            if entry is not None:
                _sync_single_raw_target(entry[0], entry[1])
