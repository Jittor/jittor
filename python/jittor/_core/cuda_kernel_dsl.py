"""High-level pure-device NVRTC ``cuda_kernel`` DSL for ``jt.code``.

Provides automatic ``__global__`` entry-point detection, automatic ``extern "C"``
wrapping (with ``static`` stripping), 1D auto-launch calculation, typed scalar
parameter normalization, trailing scratch buffer management, NVRTC ``defines`` /
``debug`` option formatting, bounded in-process kernel caching, and differentiable
``grad_fn`` support (including higher-order derivatives).

This module is strictly Python 3.7 AST-compatible.
"""

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import re
import threading

_JT = None

_C_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")

_SUPPORTED_SCALAR_TAGS = frozenset((
    "i32", "int32", "int",
    "u32", "uint32", "uint",
    "f32", "float32", "float",
    "bool", "b",
    "i64", "int64", "long",
    "u64", "uint64", "size_t",
    "f64", "float64", "double",
))

_NUMPY_DTYPE_TO_TAG = {
    "float32": "f32",
    "float64": "f64",
    "int32": "i32",
    "int64": "i64",
    "uint32": "u32",
    "uint64": "u64",
    "bool": "bool",
}

_KERNEL_CACHE_MAXSIZE = 256
_KERNEL_CACHE_LOCK = threading.Lock()
_KERNEL_CACHE = OrderedDict()

_CUDA_KERNEL_DSL_FN_CLS = None


def _jt():
    global _JT
    if _JT is None:
        import jittor as jt
        _JT = jt
    return _JT


class NamedOutputs(tuple):
    """Tuple of output Vars with attribute (``out.y``) and key (``out["y"]``) access."""

    def __new__(cls, values, names):
        vals = tuple(values)
        names_t = tuple(names)
        if len(vals) != len(names_t):
            raise ValueError(
                f"NamedOutputs values/names length mismatch ({len(vals)} vs {len(names_t)})"
            )
        obj = super(NamedOutputs, cls).__new__(cls, vals)
        obj._names = names_t
        obj._index = {name: idx for idx, name in enumerate(names_t)}
        return obj

    @property
    def names(self):
        return self._names

    def keys(self):
        return self._names

    def values(self):
        return tuple(self)

    def items(self):
        return tuple(zip(self._names, self))

    def as_dict(self):
        return dict(zip(self._names, self))

    def __getitem__(self, key):
        if isinstance(key, str):
            if key not in self._index:
                raise KeyError(key)
            return tuple.__getitem__(self, self._index[key])
        return tuple.__getitem__(self, key)

    def __contains__(self, item):
        if isinstance(item, str) and item in self._index:
            return True
        return tuple.__contains__(self, item)

    def __getattr__(self, name):
        index = object.__getattribute__(self, "_index")
        if name in index:
            return tuple.__getitem__(self, index[name])
        raise AttributeError(
            f"{type(self).__name__!r} object has no output named {name!r}"
        )

    def __repr__(self):
        fields = ", ".join(f"{k}={v!r}" for k, v in zip(self._names, self))
        return f"NamedOutputs({fields})"


# ---------------------------------------------------------------------------
# Lexical CUDA C++ scanner for __global__ kernel detection & extern "C" prep
# ---------------------------------------------------------------------------

def _is_ident_start(ch):
    return ch == "_" or ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def _is_ident_char(ch):
    return _is_ident_start(ch) or ("0" <= ch <= "9")


def _skip_line_comment(src, i):
    n = len(src)
    i += 2
    while i < n:
        if src[i] == "\\":
            if i + 1 < n and src[i + 1] == "\n":
                i += 2
                continue
            if i + 2 < n and src[i + 1] == "\r" and src[i + 2] == "\n":
                i += 3
                continue
        if src[i] == "\n":
            return i + 1
        i += 1
    return n


def _skip_block_comment(src, i):
    end = src.find("*/", i + 2)
    return len(src) if end < 0 else end + 2


def _try_skip_raw_string(src, i):
    n = len(src)
    if i > 0 and _is_ident_char(src[i - 1]):
        return -1
    q = -1
    if i + 1 < n and src[i] == "R" and src[i + 1] == '"':
        q = i + 1
    elif (i + 2 < n and src[i] in ("L", "u", "U")
          and src[i + 1] == "R" and src[i + 2] == '"'):
        q = i + 2
    elif (i + 3 < n and src[i] == "u" and src[i + 1] == "8"
          and src[i + 2] == "R" and src[i + 3] == '"'):
        q = i + 3
    else:
        return -1
    d_start = q + 1
    p = d_start
    while p < n and p - d_start <= 16 and src[p] != "(":
        ch = src[p]
        if ch in (")", "\\", '"') or ch.isspace():
            return -1
        p += 1
    if p >= n or src[p] != "(":
        return -1
    close_seq = ")" + src[d_start:p] + '"'
    close_pos = src.find(close_seq, p + 1)
    return n if close_pos < 0 else close_pos + len(close_seq)


def _skip_quoted_literal(src, i):
    n = len(src)
    quote = src[i]
    i += 1
    while i < n:
        ch = src[i]
        if ch == "\\":
            i = i + 2 if i + 1 < n else n
            continue
        if ch == quote:
            return i + 1
        if quote == "'" and ch == "\n":
            return i
        i += 1
    return n


def _skip_number_literal(src, i):
    n = len(src)
    i += 1
    while i < n:
        ch = src[i]
        if ch == "'" and i + 1 < n and src[i + 1].isalnum():
            i += 2
            continue
        if ch in ("e", "E", "p", "P") and i + 1 < n and src[i + 1] in ("+", "-"):
            i += 2
            continue
        if ch.isalnum() or ch in (".", "_"):
            i += 1
            continue
        break
    return i


def _skip_preprocessor_line(src, i):
    n = len(src)
    while i < n:
        if src[i] == "\\":
            if i + 1 < n and src[i + 1] == "\n":
                i += 2
                continue
            if i + 2 < n and src[i + 1] == "\r" and src[i + 2] == "\n":
                i += 3
                continue
        if src[i] == "\n":
            return i + 1
        i += 1
    return n


def _tokenize_cuda_source(src):
    """Tokenize CUDA source into (kind, text, start, end) tuples, skipping comments & directives.

    Token kinds: ``"ident"``, ``"string"``, ``"punct"``.
    """
    tokens = []
    n = len(src)
    i = 0
    line_start = True
    while i < n:
        ch = src[i]
        if ch in (" ", "\t", "\r", "\f", "\v"):
            i += 1
            continue
        if ch == "\n":
            line_start = True
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i = _skip_line_comment(src, i)
            line_start = True
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = _skip_block_comment(src, i)
            if "\n" in src[i:end]:
                line_start = True
            i = end
            continue
        if line_start and ch == "#":
            i = _skip_preprocessor_line(src, i)
            line_start = True
            continue
        line_start = False

        raw_end = _try_skip_raw_string(src, i)
        if raw_end >= 0:
            tokens.append(("string", src[i:raw_end], i, raw_end))
            i = raw_end
            continue
        if ch == '"' or ch == "'":
            end = _skip_quoted_literal(src, i)
            tokens.append(("string" if ch == '"' else "char", src[i:end], i, end))
            i = end
            continue
        if ch.isdigit():
            i = _skip_number_literal(src, i)
            continue
        if _is_ident_start(ch):
            start = i
            i += 1
            while i < n and _is_ident_char(src[i]):
                i += 1
            tokens.append(("ident", src[start:i], start, i))
            continue
        tokens.append(("punct", ch, i, i + 1))
        i += 1
    return tokens


def _skip_balanced_tokens(tokens, idx, open_ch, close_ch):
    depth = 1
    idx += 1
    n = len(tokens)
    while idx < n and depth > 0:
        if tokens[idx][0] == "punct":
            if tokens[idx][1] == open_ch:
                depth += 1
            elif tokens[idx][1] == close_ch:
                depth -= 1
        idx += 1
    return idx


def _find_global_kernels(source):
    """Return a list of dicts describing every ``__global__`` kernel decl/def in ``source``.

    Each entry has keys:
    - ``name``: kernel identifier string
    - ``decl_start``: character offset of the start of the declaration specifiers
    - ``has_extern_c``: True if directly preceded by ``extern "C"``
    - ``in_extern_c_block``: True if enclosed in an ``extern "C" { ... }`` block
    - ``is_template``: True if preceded by ``template <...>``
    - ``is_definition``: True if parameter list is followed by ``{``
    - ``static_spans``: list of ``(start, end)`` char offsets of ``static`` tokens on this decl
    """
    tokens = _tokenize_cuda_source(source)
    n = len(tokens)
    results = []
    brace_depth = 0
    extern_c_block_depths = []

    i = 0
    while i < n:
        kind, text, start, _end = tokens[i]

        if kind == "punct" and text == "{":
            brace_depth += 1
            i += 1
            continue
        if kind == "punct" and text == "}":
            if extern_c_block_depths and extern_c_block_depths[-1] == brace_depth:
                extern_c_block_depths.pop()
            if brace_depth > 0:
                brace_depth -= 1
            i += 1
            continue

        # Only scan top-level declarations (outside function bodies, or directly inside
        # an `extern "C" { ... }` linkage block).
        in_extern_c_block = bool(extern_c_block_depths)
        at_decl_scope = (brace_depth == len(extern_c_block_depths))
        if not at_decl_scope:
            i += 1
            continue

        # Detect `extern "C" {` linkage block opening
        if (kind == "ident" and text == "extern"
                and i + 2 < n
                and tokens[i + 1][0] == "string" and tokens[i + 1][1] == '"C"'
                and tokens[i + 2][0] == "punct" and tokens[i + 2][1] == "{"):
            brace_depth += 1
            extern_c_block_depths.append(brace_depth)
            i += 3
            continue

        # Check if a declaration starting at token `i` defines/declares a `__global__` kernel.
        decl_start_idx = i
        scan = i
        is_template = False
        has_extern_c = False
        saw_global = False
        saw_void = False
        static_spans = []
        decl_start_char = start

        # Optional leading `template <...>`
        if scan < n and tokens[scan][0] == "ident" and tokens[scan][1] == "template":
            if scan + 1 < n and tokens[scan + 1][0] == "punct" and tokens[scan + 1][1] == "<":
                is_template = True
                scan = _skip_balanced_tokens(tokens, scan + 1, "<", ">")

        while scan < n:
            tk, tt, ts, te = tokens[scan]
            if tk == "punct" and tt == "[" and scan + 1 < n and tokens[scan + 1][0] == "punct" and tokens[scan + 1][1] == "[":
                # C++11 [[...]] attribute
                scan = _skip_balanced_tokens(tokens, scan, "[", "]")
                continue
            if tk == "ident" and tt == "extern":
                if scan + 1 < n and tokens[scan + 1][0] == "string" and tokens[scan + 1][1] == '"C"':
                    has_extern_c = True
                    scan += 2
                    continue
                break
            if tk == "ident" and tt == "static":
                static_spans.append((ts, te))
                scan += 1
                continue
            if tk == "ident" and tt in ("inline", "__noinline__", "__forceinline__", "__inline_static__"):
                scan += 1
                continue
            if tk == "ident" and tt == "__launch_bounds__":
                scan += 1
                if scan < n and tokens[scan][0] == "punct" and tokens[scan][1] == "(":
                    scan = _skip_balanced_tokens(tokens, scan, "(", ")")
                continue
            if tk == "ident" and tt == "__global__":
                saw_global = True
                scan += 1
                continue
            if tk == "ident" and tt == "void" and not saw_void:
                saw_void = True
                scan += 1
                continue
            break

        if saw_global and saw_void and scan < n and tokens[scan][0] == "ident":
            kname = tokens[scan][1]
            name_idx = scan
            scan += 1
            if scan < n and tokens[scan][0] == "punct" and tokens[scan][1] == "(":
                after_params = _skip_balanced_tokens(tokens, scan, "(", ")")
                is_def = (
                    after_params < n
                    and tokens[after_params][0] == "punct"
                    and tokens[after_params][1] == "{"
                )
                is_fwd = (
                    after_params < n
                    and tokens[after_params][0] == "punct"
                    and tokens[after_params][1] == ";"
                )
                if is_def or is_fwd:
                    results.append({
                        "name": kname,
                        "decl_start": decl_start_char,
                        "has_extern_c": has_extern_c,
                        "in_extern_c_block": in_extern_c_block,
                        "is_template": is_template,
                        "is_definition": is_def,
                        "static_spans": static_spans,
                    })
                    if is_def:
                        # Skip past the kernel body so nested tokens aren't rescanned.
                        i = _skip_balanced_tokens(tokens, after_params, "{", "}")
                    else:
                        i = after_params + 1
                    continue
            i = name_idx + 1
            continue

        # Advance past non-matching token
        i = decl_start_idx + 1

    return results


def detect_cuda_kernel_name(source):
    """Extract the unique ``__global__`` CUDA kernel entry name from ``source``.

    Skips comments, preprocessor directives, string/char/raw-string literals,
    and ``__device__`` helpers. Handles ``static``, ``extern "C"``, and
    ``__launch_bounds__(...)`` qualifiers in any standard order.
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("cuda_kernel source must be a non-empty string")
    found = _find_global_kernels(source)
    if not found:
        raise ValueError("Could not detect a __global__ CUDA kernel in source")

    # Prefer definitions when both declarations and definitions exist, deduplicating names.
    defs = []
    seen = set()
    for entry in found:
        if entry["is_definition"] and entry["name"] not in seen:
            seen.add(entry["name"])
            defs.append(entry["name"])
    if not defs:
        for entry in found:
            if entry["name"] not in seen:
                seen.add(entry["name"])
                defs.append(entry["name"])

    if len(defs) > 1:
        names_str = ", ".join(repr(nm) for nm in defs)
        raise ValueError(
            f"Multiple __global__ CUDA kernels found ({names_str}); "
            "pass kernel_name explicitly"
        )
    return defs[0]


def prepare_nvrtc_kernel_source(source, kernel_name=None):
    """Prepare CUDA device source for NVRTC raw kernel compilation.

    - Auto-detects ``kernel_name`` via :func:`detect_cuda_kernel_name` when ``None``.
    - Strips ``static`` on the target ``__global__`` entry declaration/definition.
    - Prepends ``extern "C"`` if the entry kernel is not already ``extern "C"``
      (either directly or inside an ``extern "C" { ... }`` block).

    Returns ``(prepared_source, resolved_kernel_name)``.
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("cuda_kernel source must be a non-empty string")
    resolved_name = detect_cuda_kernel_name(source) if kernel_name is None else str(kernel_name)
    if not _C_IDENT_RE.fullmatch(resolved_name):
        raise ValueError(f"Invalid CUDA kernel name: {resolved_name!r}")

    found = [entry for entry in _find_global_kernels(source) if entry["name"] == resolved_name]
    if not found:
        raise ValueError(
            f"Could not find __global__ CUDA kernel {resolved_name!r} in source"
        )
    for entry in found:
        if entry["is_template"]:
            raise ValueError(
                f"Cannot prepare template __global__ kernel {resolved_name!r} "
                'for NVRTC extern "C" launch'
            )

    # Apply edits from right to left so character offsets stay valid.
    edits = []
    for entry in found:
        needs_extern_c = (not entry["has_extern_c"]) and (not entry["in_extern_c_block"])
        for s_start, s_end in entry["static_spans"]:
            # Consume one trailing space/tab if present to avoid double spaces.
            trim_end = s_end
            if trim_end < len(source) and source[trim_end] in (" ", "\t"):
                trim_end += 1
            edits.append((s_start, trim_end, ""))
        if needs_extern_c:
            edits.append((entry["decl_start"], entry["decl_start"], 'extern "C" '))

    # Sort edits descending by (start, end); removals at decl_start happen before insertion at decl_start.
    edits.sort(key=lambda item: (item[0], item[1]), reverse=True)
    out = source
    for e_start, e_end, repl in edits:
        out = out[:e_start] + repl + out[e_end:]
    return out, resolved_name


# ---------------------------------------------------------------------------
# Argument normalization, option formatting, caching & execution
# ---------------------------------------------------------------------------

def _reject_newlines(value, field_name):
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ValueError(
            f"{field_name} must not contain newlines or NUL bytes: {value!r}"
        )


def _as_nonneg_int(val, label):
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{label} must be an int, got {type(val).__name__}")
    if val < 0:
        raise ValueError(f"{label} must be non-negative, got {val}")
    return int(val)


def _as_pos_int(val, label):
    iv = _as_nonneg_int(val, label)
    if iv <= 0:
        raise ValueError(f"{label} must be positive, got {val}")
    return iv


def _normalize_shape(shape, label="shape"):
    if isinstance(shape, (str, bytes, bytearray)):
        raise TypeError(f"{label} must be a sequence of ints, not {type(shape).__name__}")
    dims = []
    for d in shape:
        dims.append(_as_nonneg_int(int(d) if not isinstance(d, bool) and hasattr(d, "__index__") else d, label))
    return tuple(dims)


def _is_single_output_spec(spec):
    if not (isinstance(spec, (tuple, list)) and len(spec) == 2):
        return False
    shape_cand, dtype_cand = spec
    if isinstance(shape_cand, (str, bytes, bytearray)):
        return False
    # If the first element itself looks like a (shape, dtype) pair, treat as multi-output.
    if (isinstance(shape_cand, (tuple, list)) and len(shape_cand) == 2
            and not isinstance(shape_cand[0], int)):
        return False
    if isinstance(dtype_cand, str):
        return True
    if type(dtype_cand).__name__ == "NanoString":
        return True
    if isinstance(shape_cand, (tuple, list)) and all(
        (not isinstance(d, bool)) and isinstance(d, int) for d in shape_cand
    ):
        return True
    if type(shape_cand).__name__ == "NanoVector":
        return True
    return False


def _normalize_outputs_dsl(outputs):
    """Normalize ``outputs`` into ``(specs_list, mode, names_or_none)``."""
    if isinstance(outputs, Mapping):
        if not outputs:
            raise ValueError("outputs mapping must not be empty")
        names = []
        specs = []
        for name, spec in outputs.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Output name must be a non-empty str, got {name!r}")
            sh, dt = spec
            specs.append((_normalize_shape(sh, f"output {name!r} shape"), dt))
            names.append(name)
        return specs, "named", tuple(names)

    if _is_single_output_spec(outputs):
        sh, dt = outputs
        return [(_normalize_shape(sh, "output shape"), dt)], "single", None

    if isinstance(outputs, (str, bytes, bytearray)) or not isinstance(outputs, Sequence):
        raise TypeError(
            "outputs must be (shape, dtype), a sequence of (shape, dtype), or a dict"
        )
    if not outputs:
        raise ValueError("outputs must contain at least one (shape, dtype) specification")
    specs = []
    for idx, item in enumerate(outputs):
        sh, dt = item
        specs.append((_normalize_shape(sh, f"output[{idx}] shape"), dt))
    return specs, "tuple", None


def _normalize_output_specs_list(output_specs):
    """Validate already-listed ``[(shape, dtype), ...]`` for ``_run_cuda_kernel_raw``."""
    if isinstance(output_specs, (str, bytes, bytearray)) or not isinstance(output_specs, Sequence):
        raise TypeError("output_specs must be a non-empty sequence of (shape, dtype) pairs")
    if not output_specs:
        raise ValueError("output_specs must not be empty")
    specs = []
    for idx, item in enumerate(output_specs):
        sh, dt = item
        specs.append((_normalize_shape(sh, f"output_specs[{idx}] shape"), dt))
    return specs


def _normalize_scratch(scratch):
    if scratch is None:
        return []
    if isinstance(scratch, Mapping):
        specs = []
        for name, spec in scratch.items():
            sh, dt = spec
            specs.append((_normalize_shape(sh, f"scratch {name!r} shape"), dt))
        return specs
    if _is_single_output_spec(scratch):
        sh, dt = scratch
        return [(_normalize_shape(sh, "scratch shape"), dt)]
    if isinstance(scratch, (str, bytes, bytearray)) or not isinstance(scratch, Sequence):
        raise TypeError(
            "scratch must be None, (shape, dtype), a sequence of (shape, dtype), or a dict"
        )
    specs = []
    for idx, item in enumerate(scratch):
        sh, dt = item
        specs.append((_normalize_shape(sh, f"scratch[{idx}] shape"), dt))
    return specs


def _normalize_inputs(inputs):
    if inputs is None:
        return []
    if isinstance(inputs, Mapping):
        return list(inputs.values())
    if isinstance(inputs, (str, bytes, bytearray)):
        raise TypeError("inputs must be a sequence or mapping of Jittor Vars, not str/bytes")
    jt = _jt()
    if isinstance(inputs, jt.Var):
        return [inputs]
    return list(inputs)


def _normalize_dim3(spec, name, *, allow_zero=False):
    check = _as_nonneg_int if allow_zero else _as_pos_int
    if not isinstance(spec, bool) and isinstance(spec, int):
        return (check(spec, name), 1, 1)
    if isinstance(spec, (tuple, list)) and 1 <= len(spec) <= 3:
        x = check(spec[0], f"{name}[0]")
        y = check(spec[1], f"{name}[1]") if len(spec) >= 2 else 1
        z = check(spec[2], f"{name}[2]") if len(spec) >= 3 else 1
        return (x, y, z)
    raise ValueError(f"{name} must be an int or 1/2/3-tuple of ints, got {spec!r}")


def _numel(shape):
    total = 1
    for d in shape:
        total *= int(d)
    return total


def _resolve_launch_config(grid, block, launch, user_output_specs, inputs_list):
    if launch is not None:
        if grid is not None:
            raise ValueError("Cannot specify both 'launch' and 'grid'")
        launch_bs = None
        if isinstance(launch, str):
            mode = launch.lower()
        elif isinstance(launch, (tuple, list)) and len(launch) == 2 and isinstance(launch[0], str):
            mode = launch[0].lower()
            launch_bs = _as_pos_int(launch[1], "launch block_size")
        else:
            raise ValueError(
                f"launch must be '1d' or ('1d', block_size), got {launch!r}"
            )
        if mode != "1d":
            raise ValueError(
                f"Unsupported launch mode {launch!r}; expected '1d' or ('1d', block_size)"
            )
        if block is not None:
            if launch_bs is not None:
                raise ValueError(
                    "Cannot specify block size in both 'launch' and 'block'"
                )
            bx, by, bz = _normalize_dim3(block, "block", allow_zero=False)
            if by != 1 or bz != 1:
                raise ValueError(
                    f"launch='1d' requires a 1D block size, got block={block!r}"
                )
            bs = bx
        else:
            bs = 256 if launch_bs is None else launch_bs

        if user_output_specs:
            n = _numel(user_output_specs[0][0])
        elif inputs_list:
            n = _numel(inputs_list[0].shape)
        else:
            n = 0
        gx = (n + bs - 1) // bs if n > 0 else 0
        return (gx, 1, 1), (bs, 1, 1)

    if grid is None or block is None:
        raise ValueError(
            "Must specify either launch='1d' (or ('1d', block_size)) "
            "or both 'grid' and 'block'"
        )
    grid_dim = _normalize_dim3(grid, "grid", allow_zero=True)
    block_dim = _normalize_dim3(block, "block", allow_zero=False)
    return grid_dim, block_dim


def _normalize_single_param(val, label):
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], str):
        tag, raw_val = val
        if tag not in _SUPPORTED_SCALAR_TAGS:
            raise ValueError(f"Unsupported scalar type tag {tag!r} for {label}")
        return (tag, raw_val)
    # Check NumPy scalars before Python built-ins because np.float64 subclasses float.
    dtype_attr = getattr(val, "dtype", None)
    item_fn = getattr(val, "item", None)
    if dtype_attr is not None and callable(item_fn):
        dt_name = str(getattr(dtype_attr, "name", dtype_attr))
        if dt_name in _NUMPY_DTYPE_TO_TAG:
            return (_NUMPY_DTYPE_TO_TAG[dt_name], item_fn())
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("i64", val)
    if isinstance(val, float):
        return ("f32", val)
    raise TypeError(
        f"Unsupported scalar parameter type {type(val).__name__} for {label}; "
        "expected bool, int, float, or (type_tag, value) tuple"
    )


def _normalize_params(params):
    if params is None:
        return ()
    if isinstance(params, Mapping):
        return tuple(
            _normalize_single_param(v, f"params[{k!r}]")
            for k, v in params.items()
        )
    if isinstance(params, (str, bytes, bytearray)) or not isinstance(params, Sequence):
        raise TypeError("params must be None, a mapping, or a sequence of scalar values")
    return tuple(
        _normalize_single_param(v, f"params[{idx}]")
        for idx, v in enumerate(params)
    )


def _format_nvrtc_options(options=(), defines=None, debug=False):
    opts = []
    if options is not None:
        if isinstance(options, (str, bytes, bytearray)):
            raise TypeError(
                "options must be a sequence of NVRTC option strings, not a single string"
            )
        for item in options:
            if not isinstance(item, str):
                raise TypeError(f"options entries must be str, got {type(item).__name__}")
            _reject_newlines(item, "options entry")
            stripped = item.strip()
            if stripped:
                opts.append(stripped)

    if defines is not None:
        if isinstance(defines, (str, bytes, bytearray)):
            raise TypeError(
                "defines must be a mapping or sequence of macro names, not a string"
            )
        if isinstance(defines, Mapping):
            items = defines.items()
        else:
            items = ((name, None) for name in defines)
        for name, val in items:
            if not isinstance(name, str):
                raise TypeError(f"defines macro name must be str, got {type(name).__name__}")
            _reject_newlines(name, "defines macro name")
            if not _C_IDENT_RE.fullmatch(name):
                raise ValueError(f"Invalid C preprocessor identifier in defines: {name!r}")
            if val is None:
                opts.append(f"-D{name}")
            elif isinstance(val, bool):
                opts.append(f"-D{name}={1 if val else 0}")
            else:
                val_str = str(val)
                _reject_newlines(val_str, f"defines value for {name}")
                opts.append(f"-D{name}={val_str}")

    if debug:
        if not any(o == "-DJT_CODE_DEBUG" or o.startswith("-DJT_CODE_DEBUG=") for o in opts):
            opts.append("-DJT_CODE_DEBUG=1")
        if "-lineinfo" not in opts and "--generate-line-info" not in opts:
            opts.append("-lineinfo")

    return tuple(opts)


def _get_or_compile_kernel(prepared_src, resolved_name, nvrtc_opts, debug):
    cache_key = (prepared_src, resolved_name, nvrtc_opts, bool(debug))
    with _KERNEL_CACHE_LOCK:
        cached = _KERNEL_CACHE.get(cache_key)
        if cached is not None:
            _KERNEL_CACHE.move_to_end(cache_key)
            return cached

    kernel = _jt().compile_cuda_kernel(
        prepared_src,
        resolved_name,
        options=nvrtc_opts,
        prelude=True,
    )

    with _KERNEL_CACHE_LOCK:
        existing = _KERNEL_CACHE.get(cache_key)
        if existing is not None:
            _KERNEL_CACHE.move_to_end(cache_key)
            return existing
        _KERNEL_CACHE[cache_key] = kernel
        while len(_KERNEL_CACHE) > _KERNEL_CACHE_MAXSIZE:
            _KERNEL_CACHE.popitem(last=False)
    return kernel


def clear_cuda_kernel_cache():
    """Clear the in-process LRU cache of NVRTC-compiled ``cuda_kernel`` handles."""
    with _KERNEL_CACHE_LOCK:
        _KERNEL_CACHE.clear()


def _infer_target_device(inputs_list):
    target_dev = -1
    for v in inputs_list:
        vid = int(v.device_id)
        if vid >= 0:
            if target_dev >= 0 and vid != target_dev:
                raise RuntimeError(
                    f"cuda_kernel inputs span multiple CUDA devices ({target_dev} vs {vid})"
                )
            target_dev = vid
    return target_dev


def _alloc_empty_outputs(user_output_specs, target_dev):
    jt = _jt()
    if target_dev >= 0:
        with jt.flag_scope(device_id=target_dev):
            return [jt.empty(sh, dt) for sh, dt in user_output_specs]
    return [jt.empty(sh, dt) for sh, dt in user_output_specs]


def _launch_user_outputs(
    kernel,
    grid_dim,
    block_dim,
    inputs_list,
    user_output_specs,
    all_output_specs,
    normalized_params,
    shared_mem,
    skip_launch,
    target_dev,
):
    if skip_launch:
        return _alloc_empty_outputs(user_output_specs, target_dev)
    raw = kernel._launch_raw(
        grid_dim,
        block_dim,
        inputs_list,
        all_output_specs,
        scalars=normalized_params,
        shared_mem=shared_mem,
    )
    jt = _jt()
    if isinstance(raw, jt.Var):
        raw_list = [raw]
    else:
        raw_list = list(raw)
    return raw_list[:len(user_output_specs)]


def _make_cuda_kernel_dsl_function():
    class _CudaKernelDslFunction(_jt().Function):
        def __init__(
            self,
            kernel,
            grid_dim,
            block_dim,
            user_output_specs,
            all_output_specs,
            normalized_params,
            shared_mem,
            skip_launch,
            target_dev,
            grad_fn,
            single_output_saved,
            output_names,
        ):
            self._kernel = kernel
            self._grid_dim = grid_dim
            self._block_dim = block_dim
            self._user_output_specs = user_output_specs
            self._all_output_specs = all_output_specs
            self._normalized_params = normalized_params
            self._shared_mem = shared_mem
            self._skip_launch = skip_launch
            self._target_dev = target_dev
            self._grad_fn = grad_fn
            self._single_output_saved = single_output_saved
            self._output_names = output_names

        def execute(self, *inputs):
            user_outs = _launch_user_outputs(
                self._kernel,
                self._grid_dim,
                self._block_dim,
                list(inputs),
                self._user_output_specs,
                self._all_output_specs,
                self._normalized_params,
                self._shared_mem,
                self._skip_launch,
                self._target_dev,
            )
            self._saved_inputs = inputs
            if self._single_output_saved:
                self._saved_outputs = user_outs[0]
                return user_outs[0]
            if self._output_names is not None:
                self._saved_outputs = NamedOutputs(user_outs, self._output_names)
            else:
                self._saved_outputs = tuple(user_outs)
            return tuple(user_outs)

        def grad(self, *grad_outputs):
            return self._grad_fn(self._saved_inputs, self._saved_outputs, *grad_outputs)

    return _CudaKernelDslFunction


def _run_cuda_kernel_impl(
    user_output_specs,
    inputs_list,
    cuda_kernel,
    *,
    kernel_name=None,
    grid=None,
    block=None,
    launch=None,
    params=None,
    scratch=None,
    shared_mem=0,
    options=(),
    defines=None,
    debug=False,
    grad_fn=None,
    single_output_saved=False,
    output_names=None,
):
    shared_mem_int = _as_nonneg_int(shared_mem, "shared_mem")
    scratch_specs = _normalize_scratch(scratch)
    normalized_params = _normalize_params(params)
    nvrtc_opts = _format_nvrtc_options(options=options, defines=defines, debug=bool(debug))
    grid_dim, block_dim = _resolve_launch_config(
        grid, block, launch, user_output_specs, inputs_list
    )

    prepared_src, resolved_name = prepare_nvrtc_kernel_source(
        cuda_kernel, kernel_name=kernel_name
    )
    kernel = _get_or_compile_kernel(prepared_src, resolved_name, nvrtc_opts, bool(debug))

    skip_launch = (grid_dim[0] == 0 or grid_dim[1] == 0 or grid_dim[2] == 0)
    target_dev = _infer_target_device(inputs_list)
    all_output_specs = list(user_output_specs) + list(scratch_specs)

    jt = _jt()
    if grad_fn is not None and not jt.flags.no_grad and inputs_list:
        from jittor._runtime.core_api import _output_requires_grad
        if _output_requires_grad(*inputs_list):
            global _CUDA_KERNEL_DSL_FN_CLS
            if _CUDA_KERNEL_DSL_FN_CLS is None:
                _CUDA_KERNEL_DSL_FN_CLS = _make_cuda_kernel_dsl_function()
            fn = _CUDA_KERNEL_DSL_FN_CLS(
                kernel,
                grid_dim,
                block_dim,
                user_output_specs,
                all_output_specs,
                normalized_params,
                shared_mem_int,
                skip_launch,
                target_dev,
                grad_fn,
                single_output_saved,
                output_names,
            )
            res = fn(*inputs_list)
            if isinstance(res, jt.Var):
                return [res]
            return list(res)

    return _launch_user_outputs(
        kernel,
        grid_dim,
        block_dim,
        inputs_list,
        user_output_specs,
        all_output_specs,
        normalized_params,
        shared_mem_int,
        skip_launch,
        target_dev,
    )


def _run_cuda_kernel_raw(
    output_specs,
    inputs,
    cuda_kernel,
    *,
    kernel_name=None,
    grid=None,
    block=None,
    launch=None,
    params=None,
    scratch=None,
    shared_mem=0,
    options=(),
    defines=None,
    debug=False,
    grad_fn=None,
):
    """Low-level entry returning a raw ``list[jt.Var]`` of user outputs (scratch stripped).

    ``output_specs`` must be a non-empty sequence of ``(shape_tuple, dtype)`` pairs
    for USER outputs only.
    """
    specs = _normalize_output_specs_list(output_specs)
    inputs_list = _normalize_inputs(inputs)
    return _run_cuda_kernel_impl(
        specs,
        inputs_list,
        cuda_kernel,
        kernel_name=kernel_name,
        grid=grid,
        block=block,
        launch=launch,
        params=params,
        scratch=scratch,
        shared_mem=shared_mem,
        options=options,
        defines=defines,
        debug=debug,
        grad_fn=grad_fn,
        single_output_saved=(len(specs) == 1),
        output_names=None,
    )


def run_cuda_kernel_code(
    outputs,
    inputs,
    cuda_kernel,
    *,
    kernel_name=None,
    grid=None,
    block=None,
    launch=None,
    params=None,
    scratch=None,
    shared_mem=0,
    options=(),
    defines=None,
    debug=False,
    grad_fn=None,
):
    """Compile (in-process via NVRTC) and launch a pure CUDA ``__global__`` kernel.

    Returns a single ``Var`` when ``outputs`` is a single ``(shape, dtype)``,
    a ``tuple`` of ``Var``s when ``outputs`` is a sequence of ``(shape, dtype)``,
    or a :class:`NamedOutputs` when ``outputs`` is a dict ``{name: (shape, dtype)}``.
    """
    user_output_specs, output_mode, output_names = _normalize_outputs_dsl(outputs)
    inputs_list = _normalize_inputs(inputs)
    raw_outs = _run_cuda_kernel_impl(
        user_output_specs,
        inputs_list,
        cuda_kernel,
        kernel_name=kernel_name,
        grid=grid,
        block=block,
        launch=launch,
        params=params,
        scratch=scratch,
        shared_mem=shared_mem,
        options=options,
        defines=defines,
        debug=debug,
        grad_fn=grad_fn,
        single_output_saved=(output_mode == "single"),
        output_names=output_names,
    )
    if output_mode == "single":
        return raw_outs[0]
    if output_mode == "named":
        return NamedOutputs(raw_outs, output_names)
    return tuple(raw_outs)


__all__ = (
    "NamedOutputs",
    "clear_cuda_kernel_cache",
    "detect_cuda_kernel_name",
    "prepare_nvrtc_kernel_source",
    "run_cuda_kernel_code",
)
