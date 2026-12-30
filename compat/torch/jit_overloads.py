"""Register eager method declarations on the active torch.jit namespace."""

import ast
import inspect
import sys
from textwrap import dedent
from threading import RLock
from types import FunctionType
import warnings

_STATE_ATTRIBUTE = '_jittor_method_overload_declarations'


def _qualified_name(function):
    if hasattr(function, '_jit_override_qualname'):
        return function._jit_override_qualname
    name = getattr(function, '__name__', None)
    if not name:
        raise RuntimeError('Could not get name of Python declaration')
    if name == '<lambda>':
        name = '_lambda'
    if '.' in name:
        raise RuntimeError('A method declaration name must be an identifier')
    module = function.__module__
    if module is None:
        raise RuntimeError("__module__ can't be None")
    if module.startswith('<torch_package_'):
        module = module.replace('<', '_').replace('>', '_')
    module = '__torch__' if module == '__main__' else '__torch__.' + module
    return module + '.' + name


def _check_overload_body(function):
    if not isinstance(function, FunctionType):
        raise TypeError('A method overload declaration must be a Python function')
    try:
        source = dedent(inspect.getsource(function))
    except OSError:
        # Dynamically defined methods can still be registered by identity.
        warnings.warn(
            'Unable to retrieve source for @torch.jit._overload function: ' + str(function),
            stacklevel=2,
        )
        return
    node = ast.parse(source, type_comments=True).body[0]
    if not isinstance(node, ast.FunctionDef):
        raise RuntimeError('Expected a single Python function overload declaration')
    body = node.body
    valid = len(body) == 1 and (
        isinstance(body[0], ast.Pass)
        or (
            isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and body[0].value.value is Ellipsis
        )
    )
    if not valid:
        raise RuntimeError(
            'Only `pass` statement or `...` can be the body of overload declaration:\n' + source
        )


class MethodOverloadRegistry:
    """State for one genuine torch.jit namespace; stores original objects."""

    def __init__(self):
        self.methods = {}
        self.class_first_lines = {}
        self.lock = RLock()

    def add(self, function, class_name, class_first_line):
        qualified = _qualified_name(function)
        with self.lock:
            classes = self.methods.setdefault(qualified, {})
            key = qualified, class_name
            if class_name in classes and self.class_first_lines[key] != class_first_line:
                raise RuntimeError(
                    'Cannot currently overload the same method name in two different classes with the same name in the same module'
                )
            self.class_first_lines.setdefault(key, class_first_line)
            classes.setdefault(class_name, []).append(function)

    def get(self, method, owner_class):
        if not hasattr(method, '__name__'):
            return None
        qualified = _qualified_name(method)
        with self.lock:
            overloads = self.methods.get(qualified, {}).get(owner_class.__name__)
            if overloads is None:
                return None
            method_line = inspect.getsourcelines(method)[1]
            lines, class_line = inspect.getsourcelines(owner_class)
            if not class_line <= method_line <= class_line + len(lines):
                raise AssertionError(
                    'Overloads are not usable when a module is redeclared within the same file: '
                    + str(method)
                )
            # Repeated lookups return the same declaration list.
            return overloads


def _namespace(function):
    candidate = getattr(function, '__globals__', {}).get('torch')
    cand_jit = getattr(candidate, 'jit', None)
    sys_jit = getattr(sys.modules.get('torch'), 'jit', None)
    valid = []
    for namespace in (cand_jit, sys_jit):
        if (
            namespace is not None
            and getattr(namespace, '_overload_method', None) is _overload_method
            and all(namespace is not seen for seen in valid)
        ):
            valid.append(namespace)
    if len(valid) > 1:
        raise RuntimeError(
            'Ambiguous torch.jit namespace ownership across multiple installed frontends; '
            'use bind_namespace(torch.jit) for detached frontends'
        )
    if len(valid) == 1:
        return valid[0]
    raise RuntimeError(
        'Method overload declaration is not bound to an installed Jittor torch.jit namespace'
    )


def _registry(namespace):
    values = vars(namespace)
    if _STATE_ATTRIBUTE not in values:
        values.setdefault(_STATE_ATTRIBUTE, MethodOverloadRegistry())
    result = values[_STATE_ATTRIBUTE]
    if not isinstance(result, MethodOverloadRegistry):
        raise RuntimeError('torch.jit method overload registry ownership changed')
    return result


def _overload_method(function):
    """Validate and register a real declaration; return the exact input object."""
    _check_overload_body(function)
    frame = inspect.currentframe()
    try:
        caller = frame.f_back
        class_name, class_first_line = caller.f_code.co_name, caller.f_code.co_firstlineno
    finally:
        del frame
    _registry(_namespace(function)).add(function, class_name, class_first_line)
    return function


def _get_overloaded_methods(method, owner_class):
    """Look up declarations after checking the class source range."""
    if not hasattr(method, '__name__'):
        return None
    return _registry(_namespace(method)).get(method, owner_class)


def bind_namespace(namespace):
    """Return ``(_overload_method, _get_overloaded_methods)`` explicitly bound to ``namespace``."""
    registry = _registry(namespace)

    def _bound_overload_method(function):
        _check_overload_body(function)
        frame = inspect.currentframe()
        try:
            caller = frame.f_back
            class_name, class_first_line = caller.f_code.co_name, caller.f_code.co_firstlineno
        finally:
            del frame
        registry.add(function, class_name, class_first_line)
        return function

    def _bound_get_overloaded_methods(method, owner_class):
        if not hasattr(method, '__name__'):
            return None
        return registry.get(method, owner_class)

    _bound_overload_method.__name__ = '_overload_method'
    _bound_get_overloaded_methods.__name__ = '_get_overloaded_methods'
    return _bound_overload_method, _bound_get_overloaded_methods
