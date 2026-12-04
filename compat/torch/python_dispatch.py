"""Thread-local Torch dispatch modes over real compatibility operators.

Modes see the registered operator, not an annotation placeholder. A callback
redispatches beneath its own stack entry, exactly as a native Python-key mode
would. Native metadata-only Vars own meta storage semantics; this module never
relabels CPU allocations or substitutes computed values.
"""
from contextlib import contextmanager
import threading

_local = threading.local()


def _get_current_dispatch_mode_stack():
    return list(getattr(_local, "stack", ()))


def _stack():
    if not hasattr(_local, "stack"):
        _local.stack = []
    return _local.stack


def _get_current_dispatch_mode():
    stack = _stack()
    return stack[-1] if stack else None


class TorchDispatchMode:
    supports_higher_order_operators = False

    def __init__(self, _dispatch_key=None):
        if _dispatch_key is not None:
            raise NotImplementedError("Jittor dispatch modes do not implement per-key mode stacks")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        raise NotImplementedError("a TorchDispatchMode must implement __torch_dispatch__")

    def __enter__(self):
        _stack().append(self)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        stack = _stack()
        if not stack or stack[-1] is not self:
            raise RuntimeError("TorchDispatchMode scopes must exit in stack order")
        stack.pop()
        return False

    @classmethod
    def is_infra_mode(cls):
        return False

    @classmethod
    def ignore_compile_internals(cls):
        return False


@contextmanager
def _pop_mode_temporarily(k=None):
    if k is not None:
        raise NotImplementedError("per-key TorchDispatchMode removal is not supported")
    stack = _stack()
    if not stack:
        raise RuntimeError("no TorchDispatchMode to remove")
    mode = stack.pop()
    try:
        yield mode
    finally:
        stack.append(mode)


@contextmanager
def _disable_current_modes():
    stack = _stack()
    saved = list(stack)
    stack.clear()
    try:
        yield saved
    finally:
        if stack:
            raise RuntimeError("a dispatch mode escaped its disabled-modes scope")
        stack.extend(saved)


def _tensor_types(args, kwargs):
    import jittor as jt
    found = []
    def visit(value):
        if isinstance(value, jt.Var):
            cls = type(value)
            # Ordinary Tensor arguments are not Python-dispatch subclasses.
            if "__torch_dispatch__" in vars(cls) and cls not in found:
                found.append(cls)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
    visit(args)
    visit(kwargs)
    return tuple(found)


def dispatch_operator(operator, implementation, args, kwargs):
    stack = _stack()
    if not stack:
        from .fake_tensor import _fake_mode_for_arguments
        owner = _fake_mode_for_arguments(args, kwargs)
        if owner is None:
            return implementation(*args, **kwargs)
        with owner:
            return dispatch_operator(operator, implementation, args, kwargs)
    with _pop_mode_temporarily() as mode:
        return mode.__torch_dispatch__(operator, _tensor_types(args, kwargs), args, kwargs)


class FunctionSchema(str):
    """A declared schema spelling with its qualified name and overload.

    Parsing mutation/alias contracts is separate from executing a mode. This
    object does not claim the native C++ FunctionSchema inspection API.
    """
    @property
    def name(self):
        return self.split("(", 1)[0].split(".", 1)[0]

    @property
    def overload_name(self):
        prefix = self.split("(", 1)[0]
        return prefix.split(".", 1)[1] if "." in prefix else ""


def call_builtin(name, implementation, args, kwargs=None):
    """Dispatch a supported frontend operation through the owned registry."""
    from .library import _library_state
    state = _library_state()
    namespace, opname = name.split("::", 1)
    op = state["dispatcher"].get_or_create(namespace, opname)
    # Stable owners are supplied by their implementation modules. No native
    # Torch function or fake implementation is installed by this boundary.
    if op._schema is None or not op._implementations:
        raise NotImplementedError("dispatch operator is not declared: " + name)
    return dispatch_operator(op, implementation, args, kwargs or {})


def _needs_python_dispatch(args, kwargs=None):
    if _get_current_dispatch_mode() is not None:
        return True
    from .fake_tensor import _fake_mode_for_arguments
    return _fake_mode_for_arguments(args, kwargs or {}) is not None
