"""Python overload declarations for eager consumers, without a script compiler.

Native Torch records overload signatures while a class is being defined; the
later Python implementation remains the eager callable. Keep those declarations
and validate their bodies rather than treating the decorators as identities.
"""
import ast
import inspect
import textwrap
import warnings


def qualified_name(obj, mangle_name=True):
    override = getattr(obj, '_jit_override_qualname', None)
    if override is not None:
        return override
    name = getattr(obj, '__name__', None)
    module = getattr(obj, '__module__', None)
    if not name or module is None:
        raise RuntimeError('Could not get qualified name of Python object')
    prefix = ('__torch__' if module == '__main__' else '__torch__.' + module) if mangle_name else module
    return prefix + '.' + ('_lambda' if name == '<lambda>' else name)


def check_body(fn):
    try:
        source = textwrap.dedent(inspect.getsource(fn))
    except OSError:
        warnings.warn('Unable to retrieve source for @torch.jit._overload function: '
                      + str(fn), stacklevel=3)
        return
    tree = ast.parse(source)
    definition = tree.body[0]
    if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise RuntimeError('Expected an overload function declaration')
    body = definition.body
    if len(body) != 1 or not (
            isinstance(body[0], ast.Pass) or
            isinstance(body[0], ast.Expr) and
            isinstance(body[0].value, ast.Constant) and
            body[0].value.value is Ellipsis):
        raise RuntimeError('Only `pass` statement or `...` can be the body of overload declaration')


class OverloadRegistry:
    """One namespace-owned declaration table, never a compiled artifact."""
    def __init__(self):
        self.functions = {}
        self.methods = {}
        self.class_lines = {}

    def function(self, fn):
        check_body(fn)
        self.functions.setdefault(qualified_name(fn), []).append(fn)
        return fn

    def method(self, fn):
        check_body(fn)
        frame = inspect.currentframe().f_back
        try:
            class_name = frame.f_code.co_name
            line = frame.f_code.co_firstlineno
        finally:
            del frame
        name = qualified_name(fn)
        key = (name, class_name)
        previous = self.class_lines.setdefault(key, line)
        if previous != line:
            raise RuntimeError('Cannot currently overload the same method name in two different '
                               'classes with the same name in the same module')
        self.methods.setdefault(name, {}).setdefault(class_name, []).append(fn)
        return fn

    def get_functions(self, name):
        return self.functions.get(name)

    def clear_functions(self, name):
        del self.functions[name]

    def get_methods(self, method, cls):
        if not hasattr(method, '__name__'):
            return None
        result = self.methods.get(qualified_name(method), {}).get(cls.__name__)
        if result is not None:
            lines, start = inspect.getsourcelines(cls)
            _, method_line = inspect.getsourcelines(method)
            if not start <= method_line <= start + len(lines):
                raise AssertionError('Overloads are not usable when a module is redeclared within the same file')
        return result

    def reject_compilation(self, obj):
        function = getattr(obj, '__func__', obj)
        if inspect.isfunction(function) and qualified_name(function) in self.functions:
            raise NotImplementedError('TorchScript compilation of overload declarations is not supported')
        for cls in type(obj).__mro__:
            for method in vars(cls).values():
                if inspect.isfunction(method) and self.methods.get(qualified_name(method), {}).get(cls.__name__):
                    raise NotImplementedError('TorchScript compilation of overload declarations is not supported')
