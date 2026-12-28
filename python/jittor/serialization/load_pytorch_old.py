"""Historical reader and pickle names backed by the current checkpoint reader.

The old zip entry point stages tensors on CPU. Direct (non-zip) checkpoints
use the caller's device just as they do through the current entry point.
"""

from . import load_pytorch as _reader


def load_pytorch(fn_name):
    return _reader._load_pytorch(fn_name, zip_on_cpu=True)


# Preserve pickle GLOBAL lookups, including the two storage dictionaries
# that the reader replaces between loads. Do not copy mutable module state.
__all__ = [name for name in vars(_reader) if not name.startswith("_")]


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(_reader, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_reader)))
