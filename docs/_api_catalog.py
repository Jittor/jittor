"""Inspect the installed wheel in one frontend per process, never in the builder."""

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
    for line in stubs.read_text(encoding='utf-8').splitlines():
        match = re.match(r'^(\s*)def (\w+)(\(.*\))\s*->', line)
        if match:
            indent, name, signature = match.groups()
            if indent and not signature.startswith('(self'):
                continue
            result.setdefault((bool(indent), name), signature.replace('_builtins.', '').replace('_numpy.', 'numpy.'))
    return result


def _signature(value, fallback):
    try:
        signature = str(inspect.signature(value))
    except (ValueError, TypeError):
        return fallback or '(...)'
    return re.sub(r'<(?:function |class )?([^<> ]+)(?: at 0x[\da-f]+)?>', r'\1', signature)


def catalog(modules):
    if modules[0].startswith('torch'):
        from jittor.compat.shim import activate
        activate()
    import jittor

    bindings = _bindings(jittor)
    pages = {}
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
            fallback = ''
            if module in ('jittor', 'jittor.ops', 'jittor.Var'):
                fallback = bindings.get((is_type, key), '(...)')
            kind = 'class' if inspect.isclass(value) else 'method' if is_type else 'function'
            items[key] = (_signature(value, fallback), kind)
        pages[module] = items
    return pages


if __name__ == '__main__':
    print(json.dumps(catalog(sys.argv[1:])))
