"""Fast, cached C++ symbol demangling shared by ``jt.profile`` and ``torch.profiler``."""

import ctypes

_demangled = {}
_demangle_fns = None


def _get_demangle_fns():
    """Load __cxa_demangle and libc free once per process without repeated
    ctypes.util.find_library subprocess forks."""
    global _demangle_fns
    if _demangle_fns is not None:
        return _demangle_fns
    lib = None
    for candidate in ("libstdc++.so.6", "libc++abi.so.1"):
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError:
            continue
    if lib is None:
        from ctypes import util as ctypes_util
        found = ctypes_util.find_library("stdc++")
        if found:
            try:
                lib = ctypes.CDLL(found)
            except OSError:
                lib = None
    if lib is None or not hasattr(lib, "__cxa_demangle"):
        _demangle_fns = (None, None)
        return _demangle_fns
    fn = lib.__cxa_demangle
    fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.POINTER(ctypes.c_int)]
    fn.restype = ctypes.c_void_p
    free_fn = ctypes.CDLL(None).free
    free_fn.argtypes = [ctypes.c_void_p]
    free_fn.restype = None
    _demangle_fns = (fn, free_fn)
    return _demangle_fns


def demangle(name):
    """Demangle an Itanium C++ symbol (e.g. ``_ZN...``) if possible."""
    if not name or not name.startswith("_Z"):
        return name
    cached = _demangled.get(name)
    if cached is not None:
        return cached
    text = name
    fn, free_fn = _get_demangle_fns()
    if fn is not None:
        status = ctypes.c_int()
        out = fn(name.encode("utf-8", "surrogateescape"), None, None, ctypes.byref(status))
        if out:
            if status.value == 0:
                text = ctypes.string_at(out).decode("utf-8", "replace")
            free_fn(ctypes.c_void_p(out))
    _demangled[name] = text
    return text


def _strip_outer_params(text):
    """Strip a trailing C++ function parameter list ``(...)`` at top level."""
    if not text.endswith(")"):
        return text
    depth_paren = 0
    depth_angle = 0
    for idx in range(len(text) - 1, -1, -1):
        ch = text[idx]
        if ch == ")":
            depth_paren += 1
        elif ch == "(":
            depth_paren -= 1
            if depth_paren == 0 and depth_angle == 0:
                head = text[:idx].rstrip()
                if head and not head.endswith("operator"):
                    return head
                return text
        elif ch == ">":
            depth_angle += 1
        elif ch == "<" and depth_angle > 0:
            depth_angle -= 1
    return text


def compact_kernel_name(name):
    """Readable single-line GPU kernel name for summary tables."""
    if not name:
        return name
    text = demangle(name)
    if text == name and not name.startswith("_Z"):
        return name
    if text.startswith("void "):
        text = text[5:]
    text = text.replace("(anonymous namespace)::", "")
    text = _strip_outer_params(text)
    return text.strip() or name
