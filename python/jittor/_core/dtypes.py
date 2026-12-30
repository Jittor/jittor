"""Native dtype names at Python, NumPy and code-generation boundaries."""
import sys
from types import BuiltinFunctionType, MemberDescriptorType
from typing import Tuple

_python_dtype_types: Tuple[type, ...] = ()
_FAST_FRONTEND_DTYPE_TYPE = None


def register_dtype_type(dtype_type):
    """Register the same explicit frontend type at both argument boundaries."""
    global _python_dtype_types, _FAST_FRONTEND_DTYPE_TYPE
    import jittor_core
    jittor_core._register_python_dtype_type(dtype_type)
    if dtype_type not in _python_dtype_types:
        _python_dtype_types += (dtype_type,)
    # A custom setter alone doesn't prove immutability. Always read the slot
    # anew and cache only strings, even for a singleton frontend.
    if (isinstance(vars(dtype_type).get("name"), MemberDescriptorType)
            and dtype_type.__setattr__ is not object.__setattr__
            and dtype_type.__getattribute__ is object.__getattribute__):
        _FAST_FRONTEND_DTYPE_TYPE = dtype_type


def is_dtype(value):
    if isinstance(value, (str,) + _python_dtype_types):
        return True
    # `import sys` used to sit here, on a path `jt.empty` hits once per allocation.
    core = sys.modules.get("jittor_core")
    native_type = getattr(core, "NanoString", None)
    return native_type is not None and isinstance(value, native_type)


#: Spellings that are not canonical jittor dtype names. Hoisted out of
#: dtype_name because that runs a few hundred times per training step and was
#: rebuilding this literal on every call.
_CANONICAL_ALIASES = {
    "float": "float32", "double": "float64", "half": "float16",
    "long": "int64", "short": "int16", "int": "int32",
    "cfloat": "complex64", "cdouble": "complex128",
}


# Keep the common spellings available even if arbitrary metadata fills the
# bounded cache before the first tensor is constructed.
_CANONICAL_NAMES = {name: name for name in (
    "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
    "uint64", "float16", "bfloat16", "float32", "float64", "complex64", "complex128",
)}
_CANONICAL_NAMES.update(_CANONICAL_ALIASES)
_CANONICAL_NAMES.update({"torch." + k: v for k, v in _CANONICAL_NAMES.items()})
_CANONICAL_NAMES_LIMIT = 256

# jittor_core may still be loading when this module is imported.
_NATIVE_DTYPE_TYPE = None


def dtype_name(value):
    """Return a canonical name for metadata; this does not enable computation."""
    global _NATIVE_DTYPE_TYPE
    cls = type(value)
    if cls is str:
        name = value
    elif cls is _FAST_FRONTEND_DTYPE_TYPE:
        try:
            name = value.name
        except AttributeError:
            name = None
        if not isinstance(name, str):
            name = _fallback_name(value)
    elif cls is _NATIVE_DTYPE_TYPE:
        # NanoString.__repr__ reads the canonical C++ name table directly.
        return repr(value)
    elif cls is BuiltinFunctionType:
        # Native cast functions such as jt.float32.
        name = value.__name__
    elif value is None:
        return None
    else:
        if _NATIVE_DTYPE_TYPE is None:
            _NATIVE_DTYPE_TYPE = getattr(sys.modules.get("jittor_core"), "NanoString", None)
            if cls is _NATIVE_DTYPE_TYPE:
                return repr(value)
        name = getattr(value, "name", None)
        if not isinstance(name, str):
            name = _fallback_name(value)
    try:
        return _CANONICAL_NAMES[name]
    except KeyError:
        canonical = name[6:] if name.startswith("torch.") else name
        canonical = _CANONICAL_ALIASES.get(canonical, canonical)
        if len(_CANONICAL_NAMES) < _CANONICAL_NAMES_LIMIT:
            _CANONICAL_NAMES[name] = canonical
        return canonical


def _fallback_name(value):
    name = getattr(value, "__name__", None)
    return name if isinstance(name, str) else str(value)


#: The native `Var.dtype` getter, resolved on first use. A frontend may wrap
#: `dtype` in a property of its own (the torch frontend does, to hand out
#: `torch.float32`), so the descriptor is taken from where that frontend keeps
#: the original when it has replaced it.
_VAR_DTYPE = None


def _var_dtype_descriptor(cls):
    return getattr(cls, "_frontend_native_dtype", None) or cls.__dict__.get("dtype")


def var_dtype_name(var):
    """The canonical dtype name of a Var, read natively.

    For code that only compares or passes on the name. Going through
    ``var.dtype`` under the torch frontend runs its Python property and builds
    a ``torch.dtype`` just to turn it back into this string: an optimizer step
    did that about twelve times per parameter.
    """
    getter = _VAR_DTYPE
    if getter is None:
        import jittor_core
        getter = _var_dtype_descriptor(jittor_core.Var)
        globals()["_VAR_DTYPE"] = getter
    return str(getter.__get__(var))


def dtype_for_compute(value):
    """Validate through the same converter used by native op arguments."""
    if value is None:
        return None
    import jittor_core
    import jittor_utils
    try:
        return jittor_core._checked_dtype_name(value)
    except jittor_utils.cc.JittorTypeError:
        # The converter's own report is the signature listing of the internal
        # `_checked_dtype_name`, which `jt.array(..., dtype=)` and
        # `jt.randn(..., dtype=)` callers never called.
        raise jittor_utils.cc.JittorTypeError(
            "unknown dtype %r; expected a jittor dtype such as 'float32', "
            "'int64' or 'bool'" % (value,)) from None
