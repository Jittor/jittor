"""Python call boundaries and state guards for the Torch replay frontend."""

import contextvars
import functools
import sys
import types
from collections import OrderedDict
from contextlib import contextmanager

import jittor as jt
from jittor._runtime.graph_replay import _no_auto, graph_replay_barrier
from jittor._runtime.step_capture import StepCapture, tracing


class _CompileScope:
    # A warmup has no native capture to refuse. Remember a disabled call
    # here as well so it cannot be retraced on the next invocation.
    reason = None


_active = contextvars.ContextVar("torch_compile", default=None)


def compiling():
    current = _active.get()
    if current is None:
        return tracing()
    if isinstance(current, types.CodeType):
        # Nonrecursive disable skips only the decorated frame. Each public
        # query delegates directly here, one frame above its Python caller.
        return sys._getframe(2).f_code is not current
    return current is not False


@contextmanager
def disabled_scope(reason, fn=None, recursive=True):
    graph_replay_barrier(reason)
    current = _active.get()
    if isinstance(current, _CompileScope):
        current.reason = reason
    disabled = False
    if not recursive and current is not None and current is not False:
        disabled = getattr(fn, "__code__", False)
    token = _active.set(disabled)
    try:
        with _no_auto():
            yield
    finally:
        _active.reset(token)


class _OpaqueState(Exception):
    pass


def python_state(fn):
    """Snapshot external Python inputs, never retaining a tensor or calling its equality.

    The replay engines own tensor versions and optimizer updates. Here we
    track bindings, scalar types and values, and the contents of ordinary
    containers. Hooks and uninspectable state require Python on every call.
    """
    state = []
    visited = set()

    def visit(value, depth=0):
        # Bound the work per call. Exceeding either limit refuses the whole
        # capture, never just the uninspected tail of the state.
        if depth > 32 or len(state) > 4096:
            raise _OpaqueState
        kind = type(value)
        if value is None or kind in (bool, int, float, complex, str, bytes):
            state.append((kind, value))
            return
        if isinstance(value, types.MethodType):
            visit(value.__self__, depth + 1)
            visit(value.__func__, depth + 1)
            return
        key = id(value)
        state.append((kind, key))
        if key in visited or isinstance(value, jt.Var):
            return
        visited.add(key)

        if isinstance(value, jt.Module):
            if value._has_hooks():
                raise _OpaqueState
            for name, item in vars(value).items():
                # These are derived views of the actual attributes, or
                # bookkeeping belonging to the automatic replay policy.
                if name in ("_modules", "_buffers", "_parameters", "_auto_graph_replay"):
                    continue
                state.append(name)
                visit(item, depth + 1)
            # User-defined class attributes and helpers can carry state
            # even when the instance has no attributes of its own.
            visit(kind, depth + 1)
        elif kind in (dict, OrderedDict):
            state.append(len(value))
            for name, item in value.items():
                visit(name, depth + 1)
                visit(item, depth + 1)
        elif kind in (tuple, list, set, frozenset):
            state.append(len(value))
            for item in value:
                visit(item, depth + 1)
        elif isinstance(value, functools.partial):
            visit(value.func, depth + 1)
            visit(value.args, depth + 1)
            visit(value.keywords, depth + 1)
        elif isinstance(value, types.FunctionType):
            if (value.__module__ or "").startswith(("jittor.", "torch.")):
                return
            code = value.__code__
            state.append(id(code))
            visit(value.__defaults__, depth + 1)
            visit(value.__kwdefaults__, depth + 1)
            for cell in value.__closure__ or ():
                try:
                    item = cell.cell_contents
                except ValueError:
                    raise _OpaqueState from None
                visit(item, depth + 1)
            for name in code.co_names:
                if name in value.__globals__:
                    visit(value.__globals__[name], depth + 1)
                elif name in ("print", "open", "globals", "eval", "exec"):
                    raise _OpaqueState
        elif isinstance(value, types.ModuleType):
            if value.__name__.split(".")[0] not in ("torch", "jittor", "math"):
                raise _OpaqueState
        elif isinstance(value, type):
            for cls in value.__mro__:
                if cls.__module__ == "builtins" or cls.__module__.startswith(("jittor.", "torch.")):
                    break
                for name, item in vars(cls).items():
                    if not name.startswith("__") or name == "__call__":
                        state.append(name)
                        # Slotted pytree output classes expose immutable descriptors.
                        # Guard the binding without treating it as instance state.
                        if isinstance(item, types.MemberDescriptorType) and item.__objclass__ is cls:
                            state.append((type(item), id(item)))
                        else:
                            visit(item, depth + 1)
        elif not kind.__module__.startswith(("torch.", "jittor.")):
            raise _OpaqueState

    try:
        visit(fn)
    except _OpaqueState:
        return None
    return state


def compiled_call(fn, replay, args, kwargs, *, call=None):
    """Check Python state before even a native fast replay can launch."""
    scope = _CompileScope()
    token = _active.set(scope)
    try:
        if replay is None:
            return fn(*args, **kwargs)
        if call is None:
            call = replay
        if replay._refused is not None:
            return call(*args, **kwargs)
        before = python_state(fn)
        if before is None:
            replay.invalidate()
            replay._refused = "hooks or opaque Python state require eager execution"
            return call(*args, **kwargs)
        if replay._capture is not None and before != replay._compile_state:
            replay.invalidate()
        replay._compile_state = before
        # Do not keep a discarded capture alive across invalidation.
        captured = replay.stats["captured"]
        warming = replay._capture is None
        output = call(*args, **kwargs)
        ran_python = warming or captured != replay.stats["captured"]
        if scope.reason or (ran_python and before != python_state(fn)):
            replay.invalidate()
            replay._refused = scope.reason or "the call modified Python state"
        return output
    finally:
        _active.reset(token)


class CompiledStep(StepCapture):
    def __call__(self, *args, **kwargs):
        return compiled_call(self._fn, self, args, kwargs, call=super().__call__)
