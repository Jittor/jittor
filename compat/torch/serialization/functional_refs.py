"""Serialize installed torch.nn.functional references without their runtime state."""

import pickle
import types

import jittor as jt

from ..api_manifest import API_PATHS
from ..context import get_install_context
from ..fidelity import fidelity_of


_NAMESPACE = "torch.nn.functional"


def _functional_name(obj):
    if not isinstance(obj, (types.BuiltinFunctionType, types.FunctionType)):
        return None
    # A delegate's Python name can differ from its public name. Require the
    # exact published owner so user replacements never become builtin aliases.
    bindings = vars(get_install_context(jt).target_namespace.nn.functional)
    for name in API_PATHS[_NAMESPACE]:
        if bindings.get(name) is obj and fidelity_of(f"{_NAMESPACE}.{name}").implementation is obj:
            return name
    return None


def _restore_functional(name):
    fn = vars(get_install_context(jt).target_namespace.nn.functional).get(name)
    if fn is None or _functional_name(fn) != name:
        raise pickle.UnpicklingError(f"Missing installed {_NAMESPACE}.{name}")
    return fn


class PortablePickler(pickle.Pickler):
    def reducer_override(self, obj):
        # Native delegates may own unpicklable local fallbacks and dispatch state.
        name = _functional_name(obj)
        if name is not None:
            return _restore_functional, (name,)
        return NotImplemented
