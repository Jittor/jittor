"""Inspect the installed wheel in one frontend per process, never in the builder."""

import ast
import functools
import importlib
import inspect
import json
from pathlib import Path
import re
import sys


def _bindings(package):
    """C++ operators lack inspect.signature. Use the wheel's typed overloads."""
    stubs = Path(package.__file__).with_name('__init__.pyi')
    result = {}
    for number, line in enumerate(stubs.read_text(encoding='utf-8').splitlines(), 1):
        match = re.match(r'^(\s*)def (\w+)(\(.*\))\s*->', line)
        if match:
            indent, name, signature = match.groups()
            if indent and not signature.startswith('(self'):
                continue
            signature = signature.replace('_builtins.', '').replace('_numpy.', 'numpy.')
            result.setdefault((bool(indent), name), (signature, number))
    return result


def _binding_for(module, key, value, var_type, bindings):
    """Only borrow a native signature when the callable really is that binding."""
    if module in ('jittor.Var', 'torch.Tensor') and inspect.ismethoddescriptor(value):
        if getattr(value, '__objclass__', None) is var_type:
            # An alias such as Var.astype can have a stale generated stub.
            # Use the descriptor's own name after checking object identity.
            original = value.__name__
            if getattr(var_type, original, None) is value:
                signature, line = bindings.get((True, original), ('', None))
                if module == 'torch.Tensor':
                    signature = re.sub(r'\bVar\b', 'Tensor', signature)
                return signature, line
    if module in ('jittor', 'jittor.ops', 'jittor.Var'):
        return bindings.get((module == 'jittor.Var', key), ('', None))
    return '', None


def _declaration_signature(doc, *, bound):
    """Recover a single PyJT signature from the installed binding's declaration."""
    if not doc or doc.count('Declaration:') != 1:
        return None
    declaration = doc.split('Declaration:', 1)[1].strip()
    match = re.fullmatch(r'[\w:<>&*\s]+\((.*)\)', declaration, re.S)
    if not match:
        return None
    params = []
    defaults = {'true': 'True', 'false': 'False', 'nullptr': 'None'}
    for index, field in enumerate(match[1].split(',') if match[1].strip() else []):
        decl, sep, default = field.strip().partition('=')
        part = re.fullmatch(r'([\w:<>&* ]+)\s+(\w+)', decl.strip())
        if not part:
            return None
        typ, name = part.groups()
        # Generated functional wrappers take the receiver as the first Var.
        # Real member functions (e.g. dlpack) already omit it.
        if bound and index == 0 and typ.strip() == 'VarHolder*':
            continue
        if sep:
            value = defaults.get(default.strip(), default.strip())
            if (typ.strip(), value) in {
                ('NanoVector', 'NanoVector()'),
                ('const vector<VarHolder*>&', 'vector<VarHolder*>()'),
                ('vector<VarHolder*>&&', '{}'),
            }:
                # An empty Python sequence is accepted for a default C++ vector.
                value = '()'
            elif value not in defaults.values() and not re.fullmatch(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?', value):
                return None
            name += '=' + value
        params.append(name)
    signature = '(' + ', '.join(params) + ')'
    try:
        ast.parse('def f' + signature + ': pass')
    except SyntaxError:
        return None
    return signature


def _signature(value, fallback):
    try:
        signature = str(inspect.signature(value))
    except (ValueError, TypeError):
        if fallback:
            return fallback
        if inspect.isbuiltin(value) or inspect.ismethoddescriptor(value):
            signature = _declaration_signature(value.__doc__, bound=inspect.ismethoddescriptor(value))
            if signature:
                return signature
        return '(...)'
    return re.sub(r'<(?:function |class )?([^<> ]+)(?: at 0x[\da-f]+)?>', r'\1', signature)


def _overloads(value, module, name):
    """Expose distinct call forms only when all declarations can be parsed."""
    if value is int:
        return ['(x=0, /)', '(string, /, base=10)']
    if value is bool:
        return ['(x=False, /)']
    if (module == 'torch.distributed' and name == 'Backend'
            and inspect.isclass(value) and issubclass(value, str) and value.__new__ is str.__new__):
        return ["(object='')", "(object, encoding='utf-8', errors='strict')"]
    if not (inspect.isbuiltin(value) or inspect.ismethoddescriptor(value)):
        return []
    if module == 'torch' and name in ('empty', 'zeros') and value.__name__ == name:
        # The size adapter accepts either a dimension sequence or size=...
        options = 'dtype=None, device=None, requires_grad=False, pin_memory=False, **kwargs'
        return ['(*size, ' + options + ')', '(*, size, ' + options + ')']
    declarations = (value.__doc__ or '').split('Declaration:')[1:]
    if len(declarations) < 2:
        return []
    variants = [_declaration_signature('Declaration:' + decl,
                                       bound=inspect.ismethoddescriptor(value))
                for decl in declarations]
    return list(dict.fromkeys(variants)) if all(variants) else []


def _extension_signature(value, module, name, core):
    """Fill gaps left by inspect for known extension types and descriptors."""
    if inspect.isclass(value):
        if issubclass(value, BaseException) and value.__init__ is RuntimeError.__init__:
            return '(*args)'
        # PyJT constructors take positional arguments only. The Var dtype
        # sentinel denotes omission, not an explicit Python None.
        constructors = {
            'Generator': '(device="cpu", /)',
            'RingBuffer': '(size, buffer=0, init=True, /)',
            'ZipFile': '(filename, mode="r", /)',
            'Var': '(v, dtype=..., /)',
            'Flags': '()',
            'DumpGraphs': '()',
            'MemInfo': '()',
            'NanoString': '(value, /)',
            'NanoVector': '(values=(), /)',
        }
        for key, signature in constructors.items():
            if value is getattr(core, key, None):
                return signature
    if (module == 'torch.Tensor' and inspect.ismethoddescriptor(value)
            and value.__name__ == name):
        # The fast path forwards keyword arguments to the original Python
        # implementation. Look up its actual parameters in the installed wheel.
        targets = {'add_': '_api_add', 'sub_': '_api_sub', 'mul_': '_api_mul',
                   'multiply_': '_api_mul', 'div_': '_api_div', 'copy_': '_copy_'}
        if name in targets:
            from jittor.compat.torch.installers.tensor import method_api

            return str(inspect.signature(getattr(method_api, targets[name])))
    return '(...)'


def _source(value, package):
    """Map wheel filenames to the package tree, never to local filesystem URLs."""
    target = inspect.unwrap(value)
    if inspect.isclass(target):
        try:
            path = inspect.getsourcefile(target)
            if path and Path(path).name.endswith('.py'):
                relative = Path(path).resolve().relative_to(package)
                return 'python/jittor/' + relative.as_posix(), inspect.getsourcelines(target)[1]
        except (TypeError, OSError, ValueError):
            # A shim class can have a virtual module but a concrete initializer.
            pass
        # Torch creates facade classes whose module is virtual. Find the first
        # owner of the actual initializer, including inherited native layers.
        target = inspect.unwrap(target.__init__)
        if isinstance(target, functools.partial):
            target = target.func
        if target is object.__init__ and type(value).__module__.startswith("jittor."):
            target = type(value).__call__
    elif (type(target).__module__, type(target).__name__) == (
            'jittor.compat.torch.native_api', 'NativeOperation'):
        # The fast dispatcher replaces __call__ at install time.
        return _source(type(target), package)
    elif type(target).__module__.startswith('jittor.') and not inspect.isroutine(target):
        target = type(target).__call__
    code = getattr(target, '__code__', None)
    if code is not None and code.co_filename.endswith('.py'):
        try:
            relative = Path(code.co_filename).resolve().relative_to(package)
        except ValueError:
            return None
        return 'python/jittor/' + relative.as_posix(), code.co_firstlineno
    if inspect.isclass(value):
        # Dynamically published distributions inherit their same-named implementation.
        # Only fall back to the base if the frontend has no initializer of its own.
        for base in value.__mro__[1:]:
            if base.__name__ == value.__name__ and base.__module__.startswith("jittor."):
                location = _source(base, package)
                if location:
                    return location
    return None


def _reexports(entries):
    """Group identical callables, keeping bound and unbound uses distinct."""
    groups = {}
    # Keep entries alive for the entire loop. Temporary descriptors can reuse
    # an id and equality on a tensor-like object need not yield a Python bool.
    for qualified, value, kind, signature in entries:
        key = (id(value), kind, signature)
        groups.setdefault(key, []).append(qualified)
    return [sorted(names) for names in groups.values() if len(names) > 1]


def catalog(modules, *, with_reexports=False):
    if modules[0].startswith('torch'):
        from jittor.compat.shim import activate
        activate()
    import jittor

    bindings = _bindings(jittor)
    package = Path(jittor.__file__).resolve().parent
    pages = {}
    exports = []
    overloads = {}
    for module in modules:
        parent, _, name = module.rpartition('.')
        is_type = name[0].isupper()
        owner = (getattr(importlib.import_module(parent), name) if is_type
                 else importlib.import_module(module))
        names = set(getattr(owner, '__all__', dir(owner)))
        # Several packages attach extra operations after declaring __all__.
        # Inspect package-owned callables, excluding incidental third-party imports.
        for candidate in dir(owner):
            if candidate.startswith('_') or candidate in names:
                continue
            value = getattr(owner, candidate)
            origin = getattr(value, '__module__', '') or ''
            if origin.split('.')[0] in ('torch', 'jittor', 'jittor_core'):
                names.add(candidate)
        items = {}
        for key in sorted(names, key=lambda item: (item.lower(), item)):
            if key.startswith('_'):
                continue
            value = getattr(owner, key)
            origin = getattr(value, '__module__', '') or ''
            if not callable(value) or (origin.split('.')[0] in (
                'abc', 'builtins', 'collections', 'contextlib', 'copy', 'dataclasses',
                'functools', 'inspect', 'logging', 'numpy', 'os', 'pathlib', 'typing',
            ) and key not in ('SymInt', 'SymFloat', 'SymBool')):
                continue
            fallback, line = _binding_for(module, key, value, jittor.jittor_core.Var, bindings)
            kind = 'class' if inspect.isclass(value) else 'method' if is_type else 'function'
            source = _source(value, package)
            if source is None and line:
                source = ('python/jittor/__init__.pyi', line)
            signature = _signature(value, fallback)
            if signature == '(...)':
                forms = _overloads(value, module, key)
                if forms:
                    signature = forms[0]
                    if len(forms) > 1:
                        overloads[module + '.' + key] = forms[1:]
                else:
                    signature = _extension_signature(value, module, key, jittor.jittor_core)
            items[key] = (signature, kind, source)
            if with_reexports:
                exports.append((module + "." + key, value, kind, signature))
        pages[module] = items
    if with_reexports:
        return {"pages": pages, "reexports": _reexports(exports), "overloads": overloads}
    return pages


if __name__ == '__main__':
    include_reexports = sys.argv[1:2] == ["--with-reexports"]
    modules = sys.argv[2:] if include_reexports else sys.argv[1:]
    print(json.dumps(catalog(modules, with_reexports=include_reexports)))
