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
