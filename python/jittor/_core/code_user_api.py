"""User-algorithm frontend for ``jt.code`` (named I/O, typed params, scratch,
Python ``grad_fn``, structured autograd/graph contracts, and pure CUDA kernel
delegation).

This module MUST remain valid Python 3.7 syntax.
"""

from collections.abc import Mapping
import os
import re
import shlex

_JT = None
_UNSET = object()

_C_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_U32_MAX = (1 << 32) - 1
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1

_PARAM_TYPE_TAGS = frozenset(("bool", "i32", "u32", "i64", "u64", "f32", "f64"))


def _jt():
    global _JT
    if _JT is None:
        import jittor as jt
        _JT = jt
    return _JT


class NamedOutputs(tuple):
    """Lightweight ``tuple`` subclass for named ``jt.code`` outputs.

    Supports tuple unpacking, integer/slice indexing, string key indexing
    (``res["a"]``), attribute access (``res.a``), ``.keys()``, ``.items()``,
    and ``.as_dict()``.
    """

    def __new__(cls, names, values):
        names_tuple = tuple(names)
        vals_tuple = tuple(values)
        if len(names_tuple) != len(vals_tuple):
            raise ValueError(
                "NamedOutputs names and values must have equal length ({} vs {})".format(
                    len(names_tuple), len(vals_tuple)
                )
            )
        index = {}
        for i, name in enumerate(names_tuple):
            if not isinstance(name, str):
                raise TypeError(
                    "NamedOutputs names must be str, got {}".format(type(name).__name__)
                )
            if name in index:
                raise ValueError(
                    "Duplicate output name in NamedOutputs: {!r}".format(name)
                )
            index[name] = i
        self = super(NamedOutputs, cls).__new__(cls, vals_tuple)
        self._names = names_tuple
        self._index = index
        return self

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                idx = self._index[key]
            except KeyError:
                raise KeyError(
                    "Unknown output name {!r}; available outputs: {}".format(
                        key, self._names
                    )
                )
            return tuple.__getitem__(self, idx)
        return tuple.__getitem__(self, key)

    def __getattr__(self, name):
        index = object.__getattribute__(self, "_index")
        if name in index:
            return tuple.__getitem__(self, index[name])
        raise AttributeError(
            "'NamedOutputs' object has no attribute {!r}; available outputs: {}".format(
                name, object.__getattribute__(self, "_names")
            )
        )

    def __dir__(self):
        base = list(super(NamedOutputs, self).__dir__())
        for name in self._names:
            if name not in base:
                base.append(name)
        return base

    @property
    def names(self):
        return self._names

    def keys(self):
        return self._names

    def values(self):
        return tuple(self)

    def items(self):
        return tuple(zip(self._names, self))

    def __contains__(self, item):
        if isinstance(item, str) and item in self._index:
            return True
        return tuple.__contains__(self, item)

    def as_dict(self):
        return dict(zip(self._names, self))

    def __repr__(self):
        parts = []
        for name, val in zip(self._names, self):
            if hasattr(val, "shape") and hasattr(val, "dtype"):
                parts.append(
                    "{}=Var(shape={}, dtype={})".format(
                        name, tuple(val.shape), val.dtype
                    )
                )
            else:
                parts.append("{}={!r}".format(name, val))
        return "NamedOutputs({})".format(", ".join(parts))


def _validate_c_ident(name, kind):
    if not isinstance(name, str):
        raise ValueError(
            "{} name must be a valid C identifier string, got {}".format(
                kind, type(name).__name__
            )
        )
    if not _C_IDENT_RE.fullmatch(name):
        raise ValueError("Invalid C identifier for {}: {!r}".format(kind, name))


def _merge_debug_define(defines, debug):
    if not debug:
        return defines
    if defines is None:
        return {"JT_CODE_DEBUG": 1}
    if isinstance(defines, (str, bytes, bytearray)):
        raise TypeError(
            "defines must be a mapping or sequence of macro names, not a string"
        )
    if isinstance(defines, Mapping):
        merged = dict(defines)
    else:
        merged = {}
        for name in defines:
            merged[name] = None
    merged["JT_CODE_DEBUG"] = 1
    return merged


def _prepend_header_prefix(prefix, user_header):
    if not prefix:
        return user_header or ""
    if user_header:
        return prefix + '\n#line 1 "jt.code header"\n' + user_header
    return prefix


def _prepend_debug_header(header, debug):
    if not debug:
        return header or ""
    prefix = "#ifndef JT_CODE_DEBUG\n#define JT_CODE_DEBUG 1\n#endif\n"
    return _prepend_header_prefix(prefix, header)


def _code_host_body_offset(src):
    if not src:
        return 0
    fn = getattr(_jt().core, "_code_host_body_offset", None)
    if fn is not None:
        return int(fn(src))
    return 0


def _check_int_range(value, lo, hi, tag, name):
    if isinstance(value, bool) or not isinstance(value, int):
        try:
            # Allow numpy integer scalars without importing numpy eagerly.
            import operator
            if isinstance(value, bool):
                raise TypeError("bool")
            value = operator.index(value)
        except TypeError:
            raise TypeError(
                "param {!r} with type {!r} requires an integer, got {}".format(
                    name, tag, type(value).__name__
                )
            )
    if value < lo or value > hi:
        raise ValueError(
            "param {!r} value {} is out of range for {!r} ([{}, {}])".format(
                name, value, tag, lo, hi
            )
        )
    return int(value)


def _normalize_params(params):
    """Validate and encode typed runtime ``params``.

    Returns ``(encoded_data, decl_block, ordered_param_specs)`` where:
    - ``encoded_data`` maps ``__jt_p_*`` keys to IEEE-754 ``float`` values;
    - ``decl_block`` is the deterministic C++ declaration block injected at
      ``host_body_offset`` (independent of runtime parameter values);
    - ``ordered_param_specs`` is a list of ``(name, type_tag, normalized_value)``
      preserving the caller's dict insertion order (for pure CUDA kernel DSL).
    """
    if params is None:
        return {}, "", []
    if not isinstance(params, Mapping):
        raise TypeError(
            "params must be a mapping of name -> value or (type_tag, value), got {}".format(
                type(params).__name__
            )
        )
    encoded_data = {}
    decl_map = {}
    ordered_specs = []
    for name, raw_val in params.items():
        _validate_c_ident(name, "params")
        if isinstance(raw_val, tuple) and len(raw_val) == 2 and isinstance(raw_val[0], str):
            tag, val = raw_val
            if tag not in _PARAM_TYPE_TAGS:
                raise ValueError(
                    "Unsupported param type tag {!r} for {!r}; expected one of {}".format(
                        tag, name, tuple(sorted(_PARAM_TYPE_TAGS))
                    )
                )
        elif isinstance(raw_val, bool):
            tag, val = "bool", raw_val
        elif isinstance(raw_val, int):
            tag, val = "i64", raw_val
        elif isinstance(raw_val, float):
            tag, val = "f64", raw_val
        else:
            # Handle numpy scalar types cleanly if passed.
            mod = getattr(type(raw_val), "__module__", "")
            tname = type(raw_val).__name__
            if mod == "numpy" and tname == "bool_":
                tag, val = "bool", bool(raw_val)
            elif mod == "numpy" and hasattr(raw_val, "__index__"):
                tag, val = "i64", int(raw_val)
            elif mod == "numpy" and hasattr(raw_val, "__float__"):
                tag, val = "f64", float(raw_val)
            else:
                raise TypeError(
                    "Unsupported param value for {!r}: {} (expected bool, int, float, "
                    "or (type_tag, value))".format(name, type(raw_val).__name__)
                )

        if tag == "bool":
            bval = bool(val)
            key = "__jt_p_{}".format(name)
            encoded_data[key] = 1.0 if bval else 0.0
            decl_map[name] = 'const bool {0} = (data.at("{1}") != 0.0); (void){0};\n'.format(
                name, key
            )
            ordered_specs.append((name, tag, bval))
        elif tag == "i32":
            ival = _check_int_range(val, _I32_MIN, _I32_MAX, tag, name)
            key = "__jt_p_{}".format(name)
            encoded_data[key] = float(ival)
            decl_map[name] = (
                'const int32_t {0} = static_cast<int32_t>(data.at("{1}")); (void){0};\n'
            ).format(name, key)
            ordered_specs.append((name, tag, ival))
        elif tag == "u32":
            ival = _check_int_range(val, 0, _U32_MAX, tag, name)
            key = "__jt_p_{}".format(name)
            encoded_data[key] = float(ival)
            decl_map[name] = (
                'const uint32_t {0} = static_cast<uint32_t>(data.at("{1}")); (void){0};\n'
            ).format(name, key)
            ordered_specs.append((name, tag, ival))
        elif tag == "i64":
            ival = _check_int_range(val, _I64_MIN, _I64_MAX, tag, name)
            lo = ival & 0xFFFFFFFF
            hi = (ival >> 32) & 0xFFFFFFFF
            key_lo = "__jt_p_{}_lo".format(name)
            key_hi = "__jt_p_{}_hi".format(name)
            encoded_data[key_lo] = float(lo)
            encoded_data[key_hi] = float(hi)
            decl_map[name] = (
                "const int64_t {0} = static_cast<int64_t>("
                '(static_cast<uint64_t>(static_cast<uint32_t>(data.at("{1}"))) << 32) | '
                'static_cast<uint64_t>(static_cast<uint32_t>(data.at("{2}")))); '
                "(void){0};\n"
            ).format(name, key_hi, key_lo)
            ordered_specs.append((name, tag, ival))
        elif tag == "u64":
            ival = _check_int_range(val, 0, _U64_MAX, tag, name)
            lo = ival & 0xFFFFFFFF
            hi = (ival >> 32) & 0xFFFFFFFF
            key_lo = "__jt_p_{}_lo".format(name)
            key_hi = "__jt_p_{}_hi".format(name)
            encoded_data[key_lo] = float(lo)
            encoded_data[key_hi] = float(hi)
            decl_map[name] = (
                "const uint64_t {0} = "
                '(static_cast<uint64_t>(static_cast<uint32_t>(data.at("{1}"))) << 32) | '
                'static_cast<uint64_t>(static_cast<uint32_t>(data.at("{2}"))); '
                "(void){0};\n"
            ).format(name, key_hi, key_lo)
            ordered_specs.append((name, tag, ival))
        elif tag == "f32":
            if isinstance(val, bool):
                raise TypeError("param {!r} with type 'f32' requires a float, not bool".format(name))
            fval = float(val)
            key = "__jt_p_{}".format(name)
            encoded_data[key] = fval
            decl_map[name] = (
                'const float {0} = static_cast<float>(data.at("{1}")); (void){0};\n'
            ).format(name, key)
            ordered_specs.append((name, tag, fval))
        else:  # "f64"
            if isinstance(val, bool):
                raise TypeError("param {!r} with type 'f64' requires a float, not bool".format(name))
            fval = float(val)
            key = "__jt_p_{}".format(name)
            encoded_data[key] = fval
            decl_map[name] = (
                'const double {0} = data.at("{1}"); (void){0};\n'
            ).format(name, key)
            ordered_specs.append((name, tag, fval))

    # Deterministic sorted declaration order prevents spurious JIT recompilation
    # when callers assemble params dicts in different key orders.
    decl_block = "".join(decl_map[k] for k in sorted(decl_map.keys()))
    return encoded_data, decl_block, ordered_specs


def _inject_param_bindings(src, decl_block):
    if not src or not decl_block:
        return src
    split = _code_host_body_offset(src)
    orig_line = 1 + src[:split].count("\n")
    return (
        src[:split]
        + "\n"
        + decl_block
        + '#line {} "jt.code source"\n'.format(orig_line)
        + src[split:]
    )


def _normalize_grad_src_list(grad_src, field_name):
    if grad_src is None:
        return []
    if isinstance(grad_src, (str, bytes, bytearray)):
        raise TypeError(
            "{} must be a sequence of source strings, not {}".format(
                field_name, type(grad_src).__name__
            )
        )
    out = []
    for item in grad_src:
        if not isinstance(item, str):
            raise TypeError(
                "{} entries must be str, got {}".format(
                    field_name, type(item).__name__
                )
            )
        out.append(item)
    return out


def _is_var(obj):
    return isinstance(obj, _jt().Var)


def _is_var_seq(obj):
    if not isinstance(obj, (list, tuple)) or len(obj) == 0:
        return False
    jt_var = _jt().Var
    for item in obj:
        if not isinstance(item, jt_var):
            return False
    return True


def _is_var_dict(obj):
    if not isinstance(obj, Mapping) or len(obj) == 0:
        return False
    jt_var = _jt().Var
    for val in obj.values():
        if not isinstance(val, jt_var):
            return False
    return True


def _parse_shape_dtype_pair(spec, label):
    if not isinstance(spec, (tuple, list)) or len(spec) != 2:
        raise ValueError(
            "{} must be a (shape, dtype) 2-tuple, got {!r}".format(label, spec)
        )
    sh, dt = spec
    if _is_var(sh) or _is_var(dt):
        raise ValueError(
            "{} must be a (shape, dtype) 2-tuple, not a Var".format(label)
        )
    return sh, dt


def _is_single_shape_and_dtype(shape_obj, dtype_obj):
    jt = _jt()
    if isinstance(dtype_obj, (str, jt.NanoString)):
        return True
    if isinstance(dtype_obj, (list, tuple)):
        return False
    if isinstance(shape_obj, jt.NanoVector):
        return True
    if isinstance(shape_obj, (list, tuple)):
        if len(shape_obj) == 0:
            return True
        if isinstance(shape_obj[0], (list, tuple, jt.NanoVector)):
            return False
        return True
    return False


def _validate_names_seq(names_obj, field_name, expected_len):
    if isinstance(names_obj, (str, bytes, bytearray)):
        raise TypeError(
            "{} must be a sequence of identifier strings, not {}".format(
                field_name, type(names_obj).__name__
            )
        )
    names = tuple(names_obj)
    if len(names) != expected_len:
        raise ValueError(
            "{} length ({}) must match count ({})".format(
                field_name, len(names), expected_len
            )
        )
    for name in names:
        _validate_c_ident(name, field_name)
    return names


def _parse_scratch(scratch):
    if scratch is None:
        return [], [], []
    shapes = []
    dtypes = []
    names = []
    if isinstance(scratch, Mapping):
        for name, spec in scratch.items():
            _validate_c_ident(name, "scratch")
            sh, dt = _parse_shape_dtype_pair(spec, "scratch[{!r}]".format(name))
            names.append(name)
            shapes.append(sh)
            dtypes.append(dt)
    elif isinstance(scratch, (str, bytes, bytearray)):
        raise TypeError(
            "scratch must be a dict of {name: (shape, dtype)} or sequence of (shape, dtype), "
            "not {}".format(type(scratch).__name__)
        )
    else:
        for i, spec in enumerate(scratch):
            sh, dt = _parse_shape_dtype_pair(spec, "scratch[{}]".format(i))
            names.append("scratch{}".format(i))
            shapes.append(sh)
            dtypes.append(dt)
    return names, shapes, dtypes


def _resolve_index_mask(items, count, name_to_idx, field_name):
    if isinstance(items, (str, bytes, bytearray)):
        raise TypeError(
            "{} must be a sequence of indices or names, not {}".format(
                field_name, type(items).__name__
            )
        )
    if count > 53:
        raise ValueError(
            "{} bitmask supports at most 53 entries, got {}".format(field_name, count)
        )
    mask = 0
    for item in items:
        if isinstance(item, str):
            if item not in name_to_idx:
                raise ValueError(
                    "Unknown name {!r} in {}; available names: {}".format(
                        item, field_name, tuple(name_to_idx.keys())
                    )
                )
            idx = name_to_idx[item]
        elif isinstance(item, int) and not isinstance(item, bool):
            if item < 0 or item >= count:
                raise ValueError(
                    "Index {} out of range for {} (valid: 0..{})".format(
                        item, field_name, count - 1
                    )
                )
            idx = item
        else:
            raise TypeError(
                "{} entries must be int or str, got {}".format(
                    field_name, type(item).__name__
                )
            )
        mask |= (1 << idx)
    return mask


_CUDA_VEC_FIELD_NAMES = frozenset(("x", "y", "z", "w"))


def _append_alias(lines, name, target, undef_cuda_vec_fields):
    lines.append("@alias({}, {})".format(name, target))
    # Avoid macro-clobbering CUDA uint3/dim3/vector members (.x/.y/.z/.w) such
    # as threadIdx.x or blockIdx.y; @name(...), name_p, name_shape0, name_view,
    # name_type, and name_dim remain fully defined.
    if undef_cuda_vec_fields and name in _CUDA_VEC_FIELD_NAMES:
        lines.append("#undef {}".format(name))


def _build_alias_header(
    input_names,
    user_output_names,
    scratch_names,
    n_in,
    n_user_outputs,
    has_grad_src,
    effective_multi_grad,
    in_mask_val,
    undef_cuda_vec_fields=False,
):
    fwd_lines = []
    if input_names:
        for i, name in enumerate(input_names):
            _append_alias(fwd_lines, name, "in{}".format(i), undef_cuda_vec_fields)
    if user_output_names:
        for i, name in enumerate(user_output_names):
            _append_alias(fwd_lines, name, "out{}".format(i), undef_cuda_vec_fields)
    for j, name in enumerate(scratch_names):
        _append_alias(
            fwd_lines, name, "out{}".format(n_user_outputs + j), undef_cuda_vec_fields
        )

    if not fwd_lines:
        return ""

    if not has_grad_src:
        return "\n".join(fwd_lines) + "\n"

    # Backward passes (both CodeOp::grad and CodeOp::grads) prepend
    # ``@alias(dout, in<k>)`` before cpu_header/cuda_header, so ``dout_dim`` is
    # always defined in backward and absent in forward. Guard output/scratch
    # aliases (whose slots may not exist in backward) and remap saved inputs
    # when ``save_inputs`` compacts backward's input list via ``pin<i>``.
    bwd_lines = []
    if input_names:
        all_in_mask = (1 << n_in) - 1
        use_pin = (
            effective_multi_grad
            and in_mask_val is not None
            and in_mask_val != all_in_mask
        )
        for i, name in enumerate(input_names):
            if use_pin:
                if (in_mask_val >> i) & 1:
                    _append_alias(
                        bwd_lines, name, "pin{}".format(i), undef_cuda_vec_fields
                    )
            else:
                _append_alias(
                    bwd_lines, name, "in{}".format(i), undef_cuda_vec_fields
                )

    bwd_body = "\n".join(bwd_lines) if bwd_lines else " "
    fwd_body = "\n".join(fwd_lines)
    return "@if(@is_def(dout_dim),\n{}\n,\n{}\n)\n".format(bwd_body, fwd_body)


def _attach_compile_flags_to_vars(res, compile_flags):
    if not compile_flags:
        return
    jt_var = _jt().Var
    if isinstance(res, jt_var):
        opts = dict(res.compile_options) if res.compile_options else {}
        if opts.get(compile_flags) != 1:
            opts[compile_flags] = 1
            res.compile_options = opts
    elif isinstance(res, (tuple, list)):
        for item in res:
            if isinstance(item, jt_var):
                opts = dict(item.compile_options) if item.compile_options else {}
                if opts.get(compile_flags) != 1:
                    opts[compile_flags] = 1
                    item.compile_options = opts


_CODE_GRAD_FN_CLS = None


def _make_code_grad_fn():
    global _CODE_GRAD_FN_CLS
    if _CODE_GRAD_FN_CLS is None:
        class _CodeGradFn(_jt().Function):
            def __init__(self, runner, grad_fn):
                self._runner = runner
                self._grad_fn = grad_fn

            def execute(self, *exec_inputs):
                outs = self._runner(exec_inputs)
                self._saved_inputs = exec_inputs
                self._saved_outputs = outs
                return outs

            def grad(self, *grad_outputs):
                return self._grad_fn(
                    self._saved_inputs, self._saved_outputs, *grad_outputs
                )

        _CODE_GRAD_FN_CLS = _CodeGradFn
    return _CODE_GRAD_FN_CLS


def _wrap_return(user_outs, return_kind, user_output_names):
    if return_kind == "single":
        return user_outs[0]
    if return_kind == "named":
        return NamedOutputs(user_output_names, user_outs)
    if return_kind == "tuple":
        return tuple(user_outs)
    return list(user_outs)


def _enhanced_code_call(orig_code, *args, **kwargs):
    """Enhanced ``jt.code`` frontend invoked by ``FastCodeWrapper`` only when
    Phase 2 user-algorithm kwargs or dict I/O are used.
    """
    jt = _jt()

    # Pop all supported kwargs explicitly so unknown kwargs fail loudly.
    shape_kw = kwargs.pop("shape", _UNSET)
    shapes_kw = kwargs.pop("shapes", _UNSET)
    dtype_kw = kwargs.pop("dtype", _UNSET)
    dtypes_kw = kwargs.pop("dtypes", _UNSET)
    inputs_kw = kwargs.pop("inputs", _UNSET)
    outputs_kw = kwargs.pop("outputs", _UNSET)
    like_kw = kwargs.pop("like", _UNSET)
    input_names_kw = kwargs.pop("input_names", _UNSET)
    output_names_kw = kwargs.pop("output_names", _UNSET)
    scratch_kw = kwargs.pop("scratch", None)

    cpu_src = kwargs.pop("cpu_src", _UNSET)
    cpu_grad_src = kwargs.pop("cpu_grad_src", _UNSET)
    cpu_header = kwargs.pop("cpu_header", _UNSET)
    cuda_src = kwargs.pop("cuda_src", _UNSET)
    cuda_grad_src = kwargs.pop("cuda_grad_src", _UNSET)
    cuda_header = kwargs.pop("cuda_header", _UNSET)
    data_kw = kwargs.pop("data", _UNSET)
    backend_kw = kwargs.pop("backend", _UNSET)

    flags_kw = kwargs.pop("flags", "")
    include_dirs_kw = kwargs.pop("include_dirs", ())
    defines_kw = kwargs.pop("defines", None)

    params_kw = kwargs.pop("params", None)
    grad_fn = kwargs.pop("grad_fn", None)
    multi_grad_kw = kwargs.pop("multi_grad", False)
    grad_output_kw = kwargs.pop("grad_output", None)
    grad_input_count_kw = kwargs.pop("grad_input_count", None)
    save_inputs_kw = kwargs.pop("save_inputs", None)
    save_outputs_kw = kwargs.pop("save_outputs", None)
    pure_kw = kwargs.pop("pure", False)
    uses_rng_kw = kwargs.pop("uses_rng", False)
    debug_kw = kwargs.pop("debug", False)
    eager_compile_kw = kwargs.pop("eager_compile", False)

    cuda_kernel_kw = kwargs.pop("cuda_kernel", None)
    kernel_name_kw = kwargs.pop("kernel_name", None)
    grid_kw = kwargs.pop("grid", None)
    block_kw = kwargs.pop("block", None)
    launch_kw = kwargs.pop("launch", None)
    shared_mem_kw = kwargs.pop("shared_mem", 0)

    if kwargs:
        unexpected = next(iter(kwargs))
        raise TypeError(
            "jt.code() got an unexpected keyword argument {!r}".format(unexpected)
        )

    # ---- 1. Parse positional & keyword I/O specs ----
    explicit_outputs = False
    explicit_output_vars = None
    user_shapes = None
    user_dtypes = None
    user_output_names = None
    return_kind = None  # "single" | "named" | "tuple" | "list"
    raw_inputs = inputs_kw
    tail_args = ()

    if like_kw is not _UNSET and like_kw is not None:
        if (
            len(args) > 0
            or shape_kw is not _UNSET
            or shapes_kw is not _UNSET
            or dtype_kw is not _UNSET
            or dtypes_kw is not _UNSET
            or outputs_kw is not _UNSET
        ):
            raise ValueError(
                "like= is mutually exclusive with positional shape/dtype arguments "
                "and shape/shapes/dtype/dtypes/outputs keyword arguments"
            )
        if not isinstance(like_kw, jt.Var):
            raise TypeError(
                "like= must be a jittor.Var, got {}".format(type(like_kw).__name__)
            )
        user_shapes = [like_kw.shape]
        user_dtypes = [like_kw.dtype]
        return_kind = "single"
    elif len(args) > 0:
        if isinstance(args[0], Mapping):
            first = args[0]
            if len(first) == 0:
                if len(args) >= 2 and (_is_var_seq(args[1]) or _is_var_dict(args[1])):
                    if raw_inputs is not _UNSET:
                        raise TypeError("jt.code() got multiple values for 'inputs'")
                    if outputs_kw is not _UNSET:
                        raise TypeError("jt.code() got multiple values for 'outputs'")
                    raw_inputs = first
                    outputs_kw = args[1]
                    tail_args = args[2:]
                else:
                    raise ValueError("outputs dict must be non-empty")
            elif _is_var_dict(first):
                if len(args) >= 2 and (_is_var_seq(args[1]) or _is_var_dict(args[1])):
                    if raw_inputs is not _UNSET:
                        raise TypeError("jt.code() got multiple values for 'inputs'")
                    if outputs_kw is not _UNSET:
                        raise TypeError("jt.code() got multiple values for 'outputs'")
                    raw_inputs = first
                    outputs_kw = args[1]
                    tail_args = args[2:]
                elif len(args) == 1:
                    if (
                        outputs_kw is not _UNSET
                        or shape_kw is not _UNSET
                        or shapes_kw is not _UNSET
                    ):
                        if raw_inputs is not _UNSET:
                            raise TypeError("jt.code() got multiple values for 'inputs'")
                        raw_inputs = first
                    else:
                        outputs_kw = first
                else:
                    raise ValueError(
                        "Cannot interpret positional dict of Vars followed by {}".format(
                            type(args[1]).__name__
                        )
                    )
            else:
                # Allocating named outputs dict: jt.code({"y": (shape, dtype)}, [inputs], ...)
                if outputs_kw is not _UNSET:
                    raise TypeError("jt.code() got multiple values for 'outputs'")
                outputs_kw = first
                if len(args) >= 2:
                    if raw_inputs is not _UNSET:
                        raise TypeError("jt.code() got multiple values for 'inputs'")
                    raw_inputs = args[1]
                    tail_args = args[2:]
        else:
            if len(args) >= 2 and (_is_var_seq(args[1]) or _is_var_dict(args[1])):
                if raw_inputs is not _UNSET:
                    raise TypeError("jt.code() got multiple values for 'inputs'")
                if outputs_kw is not _UNSET:
                    raise TypeError("jt.code() got multiple values for 'outputs'")
                raw_inputs = args[0]
                outputs_kw = args[1]
                tail_args = args[2:]
            elif len(args) >= 2:
                if shape_kw is not _UNSET or shapes_kw is not _UNSET:
                    raise TypeError("jt.code() got multiple values for 'shape'/'shapes'")
                if dtype_kw is not _UNSET or dtypes_kw is not _UNSET:
                    raise TypeError("jt.code() got multiple values for 'dtype'/'dtypes'")
                if _is_single_shape_and_dtype(args[0], args[1]):
                    shape_kw = args[0]
                    dtype_kw = args[1]
                else:
                    shapes_kw = args[0]
                    dtypes_kw = args[1]
                if len(args) >= 3:
                    if raw_inputs is not _UNSET:
                        raise TypeError("jt.code() got multiple values for 'inputs'")
                    raw_inputs = args[2]
                    tail_args = args[3:]
            else:
                raise TypeError(
                    "jt.code() expects (shape, dtype, ...), (inputs, outputs, ...), "
                    "({name: (shape, dtype)}, ...), or keyword arguments"
                )

    # Apply positional tail arguments matching native CodeOp overloads.
    if tail_args:
        tail_names = (
            "cpu_src", "cpu_grad_src", "cpu_header",
            "cuda_src", "cuda_grad_src", "cuda_header",
            "data", "backend",
        )
        if len(tail_args) > len(tail_names):
            raise TypeError(
                "jt.code() received too many positional arguments"
            )
        tail_vals = {
            "cpu_src": cpu_src,
            "cpu_grad_src": cpu_grad_src,
            "cpu_header": cpu_header,
            "cuda_src": cuda_src,
            "cuda_grad_src": cuda_grad_src,
            "cuda_header": cuda_header,
            "data": data_kw,
            "backend": backend_kw,
        }
        for idx, val in enumerate(tail_args):
            tname = tail_names[idx]
            if tail_vals[tname] is not _UNSET:
                raise TypeError(
                    "jt.code() got multiple values for argument {!r}".format(tname)
                )
            tail_vals[tname] = val
        cpu_src = tail_vals["cpu_src"]
        cpu_grad_src = tail_vals["cpu_grad_src"]
        cpu_header = tail_vals["cpu_header"]
        cuda_src = tail_vals["cuda_src"]
        cuda_grad_src = tail_vals["cuda_grad_src"]
        cuda_header = tail_vals["cuda_header"]
        data_kw = tail_vals["data"]
        backend_kw = tail_vals["backend"]

    # Resolve outputs if not already resolved via like=.
    if return_kind is None:
        if outputs_kw is not _UNSET:
            if (
                shape_kw is not _UNSET
                or shapes_kw is not _UNSET
                or dtype_kw is not _UNSET
                or dtypes_kw is not _UNSET
            ):
                raise ValueError(
                    "outputs= cannot be combined with shape/shapes/dtype/dtypes"
                )
            if isinstance(outputs_kw, Mapping):
                if len(outputs_kw) == 0:
                    raise ValueError("outputs dict must be non-empty")
                if output_names_kw is not _UNSET and output_names_kw is not None:
                    raise ValueError(
                        "output_names= cannot be combined with a dict outputs="
                    )
                names_list = []
                vals_list = []
                has_var = False
                has_spec = False
                for name, val in outputs_kw.items():
                    _validate_c_ident(name, "outputs")
                    names_list.append(name)
                    if _is_var(val):
                        has_var = True
                        vals_list.append(val)
                    else:
                        has_spec = True
                        vals_list.append(
                            _parse_shape_dtype_pair(val, "outputs[{!r}]".format(name))
                        )
                if has_var and has_spec:
                    raise ValueError(
                        "outputs dict cannot mix (shape, dtype) allocation specs and "
                        "existing Var objects"
                    )
                user_output_names = tuple(names_list)
                return_kind = "named"
                if has_var:
                    explicit_outputs = True
                    explicit_output_vars = vals_list
                else:
                    user_shapes = [p[0] for p in vals_list]
                    user_dtypes = [p[1] for p in vals_list]
            elif _is_var_seq(outputs_kw):
                explicit_outputs = True
                explicit_output_vars = list(outputs_kw)
                return_kind = "list"
            else:
                raise TypeError(
                    "outputs= must be a dict of {name: (shape, dtype)}, a dict of "
                    "{name: Var}, or a non-empty sequence of Vars"
                )
        elif shape_kw is not _UNSET or dtype_kw is not _UNSET:
            if shapes_kw is not _UNSET or dtypes_kw is not _UNSET:
                raise ValueError(
                    "Cannot combine shape/dtype with shapes/dtypes"
                )
            if shape_kw is _UNSET or dtype_kw is _UNSET:
                raise TypeError("jt.code() requires both shape and dtype")
            if _is_single_shape_and_dtype(shape_kw, dtype_kw):
                user_shapes = [shape_kw]
                user_dtypes = [dtype_kw]
                return_kind = "single"
            else:
                user_shapes = list(shape_kw)
                user_dtypes = list(dtype_kw)
                if len(user_shapes) == 0 or len(user_shapes) != len(user_dtypes):
                    raise ValueError("shapes and dtypes must be non-empty and equal length")
                return_kind = "tuple"
        elif shapes_kw is not _UNSET or dtypes_kw is not _UNSET:
            if shapes_kw is _UNSET or dtypes_kw is _UNSET:
                raise TypeError("jt.code() requires both shapes and dtypes")
            user_shapes = list(shapes_kw)
            user_dtypes = list(dtypes_kw)
            if len(user_shapes) == 0 or len(user_shapes) != len(user_dtypes):
                raise ValueError("shapes and dtypes must be non-empty and equal length")
            return_kind = "tuple"
        else:
            raise TypeError(
                "jt.code() requires output specification via (shape, dtype), "
                "(shapes, dtypes), like=var, or outputs={...}"
            )

    n_user_outputs = (
        len(explicit_output_vars) if explicit_outputs else len(user_shapes)
    )

    # Resolve optional output_names=
    if output_names_kw is not _UNSET and output_names_kw is not None:
        user_output_names = _validate_names_seq(
            output_names_kw, "output_names", n_user_outputs
        )
        if return_kind != "single":
            return_kind = "named"

    # Resolve inputs (dict or sequence) and optional input_names=
    in_vars = []
    input_names = None
    if raw_inputs is not _UNSET and raw_inputs is not None:
        if isinstance(raw_inputs, Mapping):
            if input_names_kw is not _UNSET and input_names_kw is not None:
                raise ValueError(
                    "input_names= cannot be combined with a dict inputs="
                )
            names_list = []
            for name, var in raw_inputs.items():
                _validate_c_ident(name, "inputs")
                if not _is_var(var):
                    raise TypeError(
                        "inputs[{!r}] must be a jittor.Var, got {}".format(
                            name, type(var).__name__
                        )
                    )
                names_list.append(name)
                in_vars.append(var)
            if names_list:
                input_names = tuple(names_list)
        elif isinstance(raw_inputs, (str, bytes, bytearray)):
            raise TypeError(
                "inputs must be a sequence of Vars or a dict of {name: Var}, not {}".format(
                    type(raw_inputs).__name__
                )
            )
        else:
            for i, var in enumerate(raw_inputs):
                if not _is_var(var):
                    raise TypeError(
                        "inputs[{}] must be a jittor.Var, got {}".format(
                            i, type(var).__name__
                        )
                    )
                in_vars.append(var)
            if input_names_kw is not _UNSET and input_names_kw is not None:
                input_names = _validate_names_seq(
                    input_names_kw, "input_names", len(in_vars)
                )
    elif input_names_kw is not _UNSET and input_names_kw is not None:
        input_names = _validate_names_seq(input_names_kw, "input_names", 0)
        if not input_names:
            input_names = None

    # ---- 2. Parse scratch buffers ----
    scratch_names, scratch_shapes, scratch_dtypes = _parse_scratch(scratch_kw)
    if scratch_names and explicit_outputs:
        raise ValueError(
            "scratch= cannot be combined with explicit preallocated output Vars"
        )

    # ---- 3. Parse & validate typed runtime params ----
    param_data, param_decls, ordered_param_specs = _normalize_params(params_kw)
    param_names = tuple(p[0] for p in ordered_param_specs)

    # ---- 4. Check duplicate identifiers across inputs, outputs, scratch, params ----
    seen_names = {}
    for group_name, group_names in (
        ("inputs", input_names or ()),
        ("outputs", user_output_names or ()),
        ("scratch", scratch_names),
        ("params", param_names),
    ):
        for name in group_names:
            if name in seen_names:
                raise ValueError(
                    "Duplicate identifier {!r} used in both {} and {}".format(
                        name, seen_names[name], group_name
                    )
                )
            seen_names[name] = group_name

    # ---- 5. Normalize sources, data, and validate mutually exclusive options ----
    cpu_src_str = "" if (cpu_src is _UNSET or cpu_src is None) else str(cpu_src)
    cuda_src_str = "" if (cuda_src is _UNSET or cuda_src is None) else str(cuda_src)
    cpu_header_str = "" if (cpu_header is _UNSET or cpu_header is None) else str(cpu_header)
    cuda_header_str = "" if (cuda_header is _UNSET or cuda_header is None) else str(cuda_header)
    backend_str = "" if (backend_kw is _UNSET or backend_kw is None) else str(backend_kw)
    cpu_grad_list = _normalize_grad_src_list(
        None if cpu_grad_src is _UNSET else cpu_grad_src, "cpu_grad_src"
    )
    cuda_grad_list = _normalize_grad_src_list(
        None if cuda_grad_src is _UNSET else cuda_grad_src, "cuda_grad_src"
    )
    has_grad_src = bool(cpu_grad_list) or bool(cuda_grad_list)

    if cuda_kernel_kw is not None and cuda_src_str:
        raise ValueError("cuda_kernel= cannot be combined with cuda_src=")

    if pure_kw and uses_rng_kw:
        raise ValueError("pure=True and uses_rng=True are mutually exclusive")

    if grad_fn is not None:
        if not callable(grad_fn):
            raise TypeError(
                "grad_fn must be callable, got {}".format(type(grad_fn).__name__)
            )
        if has_grad_src:
            raise ValueError(
                "grad_fn= cannot be combined with cpu_grad_src or cuda_grad_src"
            )
        if (
            multi_grad_kw
            or grad_output_kw is not None
            or grad_input_count_kw is not None
            or save_inputs_kw is not None
            or save_outputs_kw is not None
        ):
            raise ValueError(
                "grad_fn= cannot be combined with multi_grad, grad_output, "
                "grad_input_count, save_inputs, or save_outputs"
            )

    if has_grad_src and "dout" in seen_names:
        raise ValueError(
            "Identifier 'dout' is reserved when cpu_grad_src or cuda_grad_src is used"
        )

    # ---- 6. Build merged DataMap & structured autograd controls ----
    if data_kw is _UNSET or data_kw is None:
        merged_data = {}
    elif isinstance(data_kw, Mapping):
        merged_data = dict(data_kw)
    else:
        raise TypeError(
            "data must be a mapping of str -> float, got {}".format(
                type(data_kw).__name__
            )
        )

    merged_data.update(param_data)

    if uses_rng_kw:
        merged_data["uses_rng"] = 1.0
    if debug_kw:
        merged_data["_jt_code_debug"] = 1.0

    has_multi_grad_controls = (
        grad_output_kw is not None
        or grad_input_count_kw is not None
        or save_inputs_kw is not None
        or save_outputs_kw is not None
    )
    effective_multi_grad = bool(multi_grad_kw) or bool(merged_data.get("multi_grad", 0))
    if has_multi_grad_controls and not effective_multi_grad:
        raise ValueError(
            "grad_output, grad_input_count, save_inputs, and save_outputs require multi_grad=True"
        )
    if multi_grad_kw:
        merged_data["multi_grad"] = 1.0

    in_name_to_idx = (
        {name: i for i, name in enumerate(input_names)} if input_names else {}
    )
    user_out_name_to_idx = (
        {name: i for i, name in enumerate(user_output_names)}
        if user_output_names
        else {}
    )
    all_out_name_to_idx = dict(user_out_name_to_idx)
    for j, sname in enumerate(scratch_names):
        all_out_name_to_idx[sname] = n_user_outputs + j

    total_outputs = n_user_outputs + len(scratch_names)
    in_mask_val = None

    if effective_multi_grad:
        if grad_output_kw is not None:
            if isinstance(grad_output_kw, str):
                if grad_output_kw not in user_out_name_to_idx:
                    raise ValueError(
                        "Unknown grad_output name {!r}; available outputs: {}".format(
                            grad_output_kw, tuple(user_out_name_to_idx.keys())
                        )
                    )
                grad_out_idx = user_out_name_to_idx[grad_output_kw]
            elif isinstance(grad_output_kw, int) and not isinstance(grad_output_kw, bool):
                if grad_output_kw < 0 or grad_output_kw >= n_user_outputs:
                    raise ValueError(
                        "grad_output index {} out of range (valid: 0..{})".format(
                            grad_output_kw, n_user_outputs - 1
                        )
                    )
                grad_out_idx = grad_output_kw
            else:
                raise TypeError(
                    "grad_output must be an int index or output name str, got {}".format(
                        type(grad_output_kw).__name__
                    )
                )
            merged_data["multi_grad_output"] = float(grad_out_idx)

        if grad_input_count_kw is not None:
            if isinstance(grad_input_count_kw, bool) or not isinstance(grad_input_count_kw, int):
                raise TypeError(
                    "grad_input_count must be an int, got {}".format(
                        type(grad_input_count_kw).__name__
                    )
                )
            if grad_input_count_kw <= 0 or grad_input_count_kw > len(in_vars):
                raise ValueError(
                    "grad_input_count {} must be between 1 and {}".format(
                        grad_input_count_kw, len(in_vars)
                    )
                )
            merged_data["multi_grad_input_count"] = float(grad_input_count_kw)

        if save_inputs_kw is not None:
            in_mask_val = _resolve_index_mask(
                save_inputs_kw, len(in_vars), in_name_to_idx, "save_inputs"
            )
            merged_data["multi_grad_read_inputs_mask"] = float(in_mask_val)
        elif "multi_grad_read_inputs_mask" in merged_data:
            in_mask_val = int(merged_data["multi_grad_read_inputs_mask"])

        if save_outputs_kw is not None:
            out_mask_val = _resolve_index_mask(
                save_outputs_kw, total_outputs, all_out_name_to_idx, "save_outputs"
            )
            merged_data["multi_grad_read_outputs_mask"] = float(out_mask_val)
        elif scratch_names and "multi_grad_read_outputs_mask" not in merged_data:
            # Automatically exclude scratch buffers from backward unless requested.
            merged_data["multi_grad_read_outputs_mask"] = float(
                (1 << n_user_outputs) - 1
            )

    # ---- 7. Build compile flags (including JT_CODE_DEBUG=1 when debug=True) ----
    from jittor._core.code_compile import _format_compile_flags

    eff_defines = _merge_debug_define(defines_kw, debug_kw)
    compile_flags = _format_compile_flags(
        flags=flags_kw,
        include_dirs=include_dirs_kw,
        defines=eff_defines,
    )

    # ---- 8. Pure cuda_kernel= path vs CodeOp path ----
    use_pure_cuda_kernel = False
    if cuda_kernel_kw is not None:
        if int(jt.flags.use_cuda) == 0 and cpu_src_str:
            use_pure_cuda_kernel = False
        else:
            use_pure_cuda_kernel = True

    if use_pure_cuda_kernel:
        if explicit_outputs:
            raise ValueError(
                "cuda_kernel= does not support explicit preallocated output Vars"
            )
        output_specs = [
            (tuple(int(d) for d in sh), dt)
            for sh, dt in zip(user_shapes, user_dtypes)
        ]
        scratch_specs = (
            [
                (tuple(int(d) for d in sh), dt)
                for sh, dt in zip(scratch_shapes, scratch_dtypes)
            ]
            if scratch_shapes
            else None
        )
        nvrtc_options = []
        if include_dirs_kw is not None:
            if isinstance(include_dirs_kw, (str, bytes, bytearray, os.PathLike)):
                raise TypeError(
                    "include_dirs must be a sequence of path strings or PathLike objects, "
                    "not a single path"
                )
            for item in include_dirs_kw:
                nvrtc_options.append("-I" + os.fspath(item))
        if flags_kw is not None:
            if isinstance(flags_kw, (bytes, bytearray)):
                raise TypeError("flags must be str or a sequence of str, not bytes")
            if isinstance(flags_kw, str):
                if flags_kw.strip():
                    nvrtc_options.extend(shlex.split(flags_kw))
            else:
                for item in flags_kw:
                    if not isinstance(item, str):
                        raise TypeError(
                            "flags entries must be str, got {}".format(
                                type(item).__name__
                            )
                        )
                    stripped = item.strip()
                    if stripped:
                        nvrtc_options.append(stripped)
        dsl_params = (
            {name: (tag, val) for name, tag, val in ordered_param_specs}
            if ordered_param_specs
            else None
        )

        def _launch_once(exec_inputs):
            from jittor._core.cuda_kernel_dsl import _run_cuda_kernel_raw

            user_outs = list(
                _run_cuda_kernel_raw(
                    output_specs,
                    list(exec_inputs),
                    cuda_kernel_kw,
                    kernel_name=kernel_name_kw,
                    grid=grid_kw,
                    block=block_kw,
                    launch=launch_kw,
                    params=dsl_params,
                    scratch=scratch_specs,
                    shared_mem=shared_mem_kw,
                    options=tuple(nvrtc_options),
                    defines=eff_defines,
                    debug=bool(debug_kw),
                    grad_fn=None,
                )
            )
            if eager_compile_kw:
                jt.sync(user_outs, False, False)
            if pure_kw and jt.flags.keep_graph == 2:
                from jittor._runtime.step_capture import _remember_pure_code
                for v in user_outs:
                    _remember_pure_code(v)
            return _wrap_return(user_outs, return_kind, user_output_names)
    else:
        # Inject @alias directives and debug header into cpu_header / cuda_header.
        cpu_alias_header = _build_alias_header(
            input_names=input_names,
            user_output_names=user_output_names,
            scratch_names=scratch_names,
            n_in=len(in_vars),
            n_user_outputs=n_user_outputs,
            has_grad_src=has_grad_src,
            effective_multi_grad=effective_multi_grad,
            in_mask_val=in_mask_val,
            undef_cuda_vec_fields=False,
        )
        cuda_alias_header = _build_alias_header(
            input_names=input_names,
            user_output_names=user_output_names,
            scratch_names=scratch_names,
            n_in=len(in_vars),
            n_user_outputs=n_user_outputs,
            has_grad_src=has_grad_src,
            effective_multi_grad=effective_multi_grad,
            in_mask_val=in_mask_val,
            undef_cuda_vec_fields=True,
        )
        debug_prefix = (
            "#ifndef JT_CODE_DEBUG\n#define JT_CODE_DEBUG 1\n#endif\n"
            if debug_kw
            else ""
        )

        eff_cpu_header = (
            _prepend_header_prefix(debug_prefix + cpu_alias_header, cpu_header_str)
            if (cpu_src_str or cpu_grad_list)
            else cpu_header_str
        )
        eff_cuda_header = (
            _prepend_header_prefix(debug_prefix + cuda_alias_header, cuda_header_str)
            if (cuda_src_str or cuda_grad_list)
            else cuda_header_str
        )

        # Inject typed runtime param declarations into forward and grad sources.
        eff_cpu_src = _inject_param_bindings(cpu_src_str, param_decls)
        eff_cuda_src = _inject_param_bindings(cuda_src_str, param_decls)
        eff_cpu_grad = [
            _inject_param_bindings(g, param_decls) for g in cpu_grad_list
        ]
        eff_cuda_grad = [
            _inject_param_bindings(g, param_decls) for g in cuda_grad_list
        ]

        all_shapes = None if explicit_outputs else (list(user_shapes) + list(scratch_shapes))
        all_dtypes = None if explicit_outputs else (list(user_dtypes) + list(scratch_dtypes))
        use_single_native = (not explicit_outputs) and (len(all_shapes) == 1) and (return_kind == "single")

        def _invoke_orig(exec_inputs):
            call_kwargs = {
                "cpu_src": eff_cpu_src,
                "cpu_grad_src": eff_cpu_grad,
                "cpu_header": eff_cpu_header,
                "cuda_src": eff_cuda_src,
                "cuda_grad_src": eff_cuda_grad,
                "cuda_header": eff_cuda_header,
                "data": dict(merged_data),
                "backend": backend_str,
            }
            if explicit_outputs:
                return orig_code(list(exec_inputs), explicit_output_vars, **call_kwargs)
            if use_single_native:
                return orig_code(
                    all_shapes[0], all_dtypes[0], list(exec_inputs), **call_kwargs
                )
            return orig_code(all_shapes, all_dtypes, list(exec_inputs), **call_kwargs)

        def _launch_once(exec_inputs):
            if compile_flags:
                prev_opts = jt.flags.compile_options
                merged_opts = dict(prev_opts) if prev_opts else {}
                merged_opts[compile_flags] = 1
                jt.flags.compile_options = merged_opts
                try:
                    raw_res = _invoke_orig(exec_inputs)
                finally:
                    jt.flags.compile_options = prev_opts
                _attach_compile_flags_to_vars(raw_res, compile_flags)
            else:
                raw_res = _invoke_orig(exec_inputs)

            all_outs = [raw_res] if isinstance(raw_res, jt.Var) else list(raw_res)
            if eager_compile_kw:
                jt.sync(all_outs, False, False)
            user_outs = all_outs[:n_user_outputs]
            if pure_kw and jt.flags.keep_graph == 2:
                from jittor._runtime.step_capture import _remember_pure_code
                for v in user_outs:
                    _remember_pure_code(v)
            return _wrap_return(user_outs, return_kind, user_output_names)

    # ---- 9. Optional Python grad_fn via jt.Function (skipped under no_grad) ----
    if grad_fn is not None and not jt.flags.no_grad:
        from jittor._core.flags import _output_requires_grad
        if in_vars and _output_requires_grad(*in_vars):
            fn_cls = _make_code_grad_fn()
            fn = fn_cls(_launch_once, grad_fn)
            taped_res = fn(*in_vars)
            if return_kind == "single":
                return taped_res
            if isinstance(taped_res, jt.Var):
                taped_list = [taped_res]
            else:
                taped_list = list(taped_res)
            return _wrap_return(taped_list, return_kind, user_output_names)

    return _launch_once(in_vars)


__all__ = (
    "NamedOutputs",
    "_enhanced_code_call",
)
