"""Torch serialization composed from module-owned codecs and readers."""
import os
from typing import Any, Callable, Dict, Optional, Union
from .portable import load, save
from .safetensors import _install_safetensors_shim as _install_safetensors_shim
from ..fidelity import Fidelity, register_api_bindings
from .security import add_safe_globals, get_safe_globals, clear_safe_globals, safe_globals

DEFAULT_PROTOCOL = 2
MAP_LOCATION = Optional[Union[Callable[[Any, str], Any], Any, str, Dict[str, str]]]
_ZIP_LOCAL_HEADER_MAGIC = b"PK\x03\x04"


def _is_zipfile(f) -> bool:
    """Return True when ``f`` starts with the ZIP local file header magic."""
    if isinstance(f, (str, os.PathLike)):
        with open(f, "rb") as stream:
            return stream.read(4) == _ZIP_LOCAL_HEADER_MAGIC
    start = f.tell()
    try:
        header = f.read(4)
    finally:
        f.seek(start)
    return header == _ZIP_LOCAL_HEADER_MAGIC


def install(ctx):
    g = ctx.target_namespace
    g.save = save
    g.load = load
    g._vj_pickle_load = load
    g._vj_pickle_save = save
    module = ctx.registry.ensure("torch.serialization")
    module.add_safe_globals = add_safe_globals
    module.get_safe_globals = get_safe_globals
    module.clear_safe_globals = clear_safe_globals
    module.safe_globals = safe_globals
    module.DEFAULT_PROTOCOL = DEFAULT_PROTOCOL
    module.MAP_LOCATION = MAP_LOCATION
    def _get_layout(name):
        attr = str(name).split(".")[-1]
        return getattr(g, attr, getattr(g, "strided", name))

    module._is_zipfile = _is_zipfile
    module._get_layout = _get_layout
    module.load = load
    module.save = save
    register_api_bindings(module, "torch.serialization",
        ("add_safe_globals", "get_safe_globals", "clear_safe_globals", "safe_globals"),
        Fidelity.APPROXIMATE, "Explicit user allowlist for supported restricted pickle readers")
    register_api_bindings(g, "torch", ("save", "load"), Fidelity.APPROXIMATE,
        "Portable tensor pickle and supported Torch zip storages; restricted "
        "unpickling is the default, native-only formats require explicit unsafe opt-in")


__all__ = ["load", "save", "install", "DEFAULT_PROTOCOL"]
