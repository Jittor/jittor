"""Bind public Torch operands before forwarding to native callables."""

_BINARY = ("input", "other")
BITWISE_BINARY = frozenset(("bitwise_and", "bitwise_or", "bitwise_xor"))
BITWISE = BITWISE_BINARY | {"bitwise_not"}
OUT_OPERANDS = {
    **dict.fromkeys(BITWISE_BINARY, _BINARY),
    "bitwise_not": ("input",),
    "bmm": ("input", "mat2"),
    "maximum": _BINARY,
    "minimum": _BINARY,
}

# These delegates also accept native spellings. Check both names at the
# same position, so a positional value plus either alias is a duplicate.
_NATIVE_ALIASES = {
    "atan2": ("y", "x"),
    "arctan2": ("y", "x"),
    "hypot": ("a", "b"),
}


def bind_out_operands(op, args, kwargs):
    """Extract out= and consume only the contiguous prefix of named operands."""
    kwargs = dict(kwargs)
    out = kwargs.pop("out", None)
    aliases = _NATIVE_ALIASES.get(op)
    for position, name in enumerate(OUT_OPERANDS.get(op, _BINARY)):
        for key in ((name, aliases[position]) if aliases else (name,)):
            if key not in kwargs:
                continue
            if position < len(args):
                raise TypeError(f"{op} received {key} more than once")
            if position == len(args):
                args += (kwargs.pop(key),)
    return args, kwargs, out
