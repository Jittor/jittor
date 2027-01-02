"""Public zero-copy ``jt.code`` handle and in-process NVRTC CUDA kernel APIs."""

from collections.abc import Mapping
import os
import re
import struct

from .code_user_api import (
    NamedOutputs,
    _make_code_grad_fn,
    _merge_debug_define,
    _prepend_debug_header,
)

_JT = None


def _jt():
    global _JT
    if _JT is None:
        import jittor as jt
        _JT = jt
    return _JT


_SCALAR_KIND_32 = 5  # CudaLaunchOp::kScalar32
_SCALAR_KIND_64 = 6  # CudaLaunchOp::kScalar64
_PARAM_INPUT = 0     # CudaLaunchOp::kInputPtr
_PARAM_OUTPUT = 1    # CudaLaunchOp::kOutputPtr
_PARAM_NULL = 4      # CudaLaunchOp::kNullPtr

_C_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
_SAFE_INCLUDE_PATH_RE = re.compile(r"^[A-Za-z0-9_./:@%+=,-]+\Z")
_SAFE_DEFINE_VAL_RE = re.compile(r"^[A-Za-z0-9_./+-]+\Z")


def _reject_newlines(value, field_name):
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ValueError(
            f"{field_name} must not contain newlines or NUL bytes: {value!r}"
        )


def _quote_flag_value(value, field_name, *, allow_unspaced_double_quotes=False):
    _reject_newlines(value, field_name)
    # Jittor's C++ shsplit() counts both ' and " together for quote parity
    # without escape tracking, so embedded quotes inside space-containing tokens
    # or odd quote counts can corrupt subsequent compiler flags.
    if "'" in value:
        raise ValueError(
            f"{field_name} must not contain single-quote characters: {value!r}"
        )
    if '"' in value:
        if (
            allow_unspaced_double_quotes
            and os.name != "nt"
            and " " not in value
            and "\t" not in value
            and value.count('"') % 2 == 0
        ):
            return "'" + value + "'"
        raise ValueError(
            f"{field_name} must not contain double-quote characters: {value!r}"
        )
    if os.name == "nt":
        return '"' + value + '"'
    return "'" + value + "'"


def _format_compile_flags(flags="", include_dirs=(), defines=None):
    """Format ``flags``, ``include_dirs``, and ``defines`` into Jittor's
    ``FLAGS: ... `` compile_options key, or ``""`` when empty.
    """
    parts = []

    if include_dirs is not None:
        if isinstance(include_dirs, (str, bytes, bytearray, os.PathLike)):
            raise TypeError(
                "include_dirs must be a sequence of path strings or PathLike objects, "
                "not a single path"
            )
        for item in include_dirs:
            path = os.fspath(item)
            if not isinstance(path, str):
                raise TypeError(
                    f"include_dirs entries must be str or PathLike[str], "
                    f"got {type(item).__name__}"
                )
            _reject_newlines(path, "include_dirs entry")
            if not path:
                raise ValueError("include_dirs entries must be non-empty")
            if _SAFE_INCLUDE_PATH_RE.fullmatch(path):
                parts.append(f"-I{path}")
            else:
                parts.append("-I" + _quote_flag_value(path, "include_dirs entry"))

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
                raise TypeError(
                    f"defines macro name must be str, got {type(name).__name__}"
                )
            _reject_newlines(name, "defines macro name")
            if not _C_IDENT_RE.fullmatch(name):
                raise ValueError(
                    f"Invalid C preprocessor identifier in defines: {name!r}"
                )
            if val is None:
                parts.append(f"-D{name}")
            elif isinstance(val, bool):
                parts.append(f"-D{name}={1 if val else 0}")
            else:
                val_str = str(val)
                _reject_newlines(val_str, f"defines value for {name}")
                if not val_str:
                    parts.append(f"-D{name}=")
                elif _SAFE_DEFINE_VAL_RE.fullmatch(val_str):
                    parts.append(f"-D{name}={val_str}")
                else:
                    parts.append(
                        f"-D{name}="
                        + _quote_flag_value(
                            val_str,
                            f"defines value for {name}",
                            allow_unspaced_double_quotes=True,
                        )
                    )

    if flags is not None:
        if isinstance(flags, (bytes, bytearray)):
            raise TypeError("flags must be str or a sequence of str, not bytes")
        if isinstance(flags, str):
            _reject_newlines(flags, "flags")
            stripped = flags.strip()
            if stripped:
                parts.append(stripped)
        else:
            for item in flags:
                if not isinstance(item, str):
                    raise TypeError(
                        f"flags entries must be str, got {type(item).__name__}"
                    )
                _reject_newlines(item, "flags entry")
                stripped = item.strip()
                if stripped:
                    parts.append(stripped)

    if not parts:
        return ""
    return "FLAGS: " + " ".join(parts) + " "


class _CompiledCodeWithGrad:
    """Thin autograd wrapper around a ``CompiledCodeHandle`` for ``grad_fn=``."""

    def __init__(self, handle, grad_fn):
        self.handle = handle
        self._grad_fn = grad_fn

    def __repr__(self):
        return "<jittor._CompiledCodeWithGrad handle={!r}>".format(self.handle)

    def __call__(self, *args, **kwargs):
        jt = _jt()
        if jt.flags.no_grad:
            return self.handle(*args, **kwargs)

        shape_obj = None
        dtype_obj = None
        inputs_obj = None
        scalars_obj = None
        data_obj = None

        nargs = len(args)
        if nargs >= 1:
            shape_obj = args[0]
        if nargs >= 2:
            dtype_obj = args[1]
        if nargs >= 3:
            inputs_obj = args[2]
        if nargs >= 4:
            scalars_obj = args[3]
        if nargs >= 5:
            data_obj = args[4]
        if nargs > 5:
            raise TypeError(
                "CompiledCodeHandle takes at most 5 positional arguments"
            )

        for k, v in kwargs.items():
            if k in ("shape", "shapes"):
                shape_obj = v
            elif k in ("dtype", "dtypes"):
                dtype_obj = v
            elif k == "inputs":
                inputs_obj = v
            elif k == "scalars":
                scalars_obj = v
            elif k == "data":
                data_obj = v
            else:
                raise TypeError(
                    "CompiledCodeHandle got unexpected keyword argument {!r}".format(k)
                )

        if shape_obj is None or dtype_obj is None or inputs_obj is None:
            return self.handle(*args, **kwargs)
        inputs_list = list(inputs_obj)
        from jittor._core.flags import _output_requires_grad
        if not inputs_list or not _output_requires_grad(*inputs_list):
            return self.handle(
                shape_obj, dtype_obj, inputs_list, scalars_obj, data_obj
            )

        is_single = [False]

        def _runner(exec_inputs):
            res = self.handle(
                shape_obj, dtype_obj, list(exec_inputs), scalars_obj, data_obj
            )
            is_single[0] = isinstance(res, jt.Var)
            return res

        fn_cls = _make_code_grad_fn()
        fn = fn_cls(_runner, self._grad_fn)
        taped = fn(*inputs_list)
        if is_single[0]:
            return taped
        return tuple(taped)


def compile_code(
    cpu_src="",
    cpu_header="",
    cpu_grad_src=(),
    cuda_src="",
    cuda_header="",
    cuda_grad_src=(),
    scalar_names=(),
    backend="",
    multi_grad=False,
    *,
    default_data=None,
    flags="",
    include_dirs=(),
    defines=None,
    debug=False,
    grad_fn=None,
):
    """Pre-intern and compile a reusable zero-copy ``jt.code`` handle.

    Calling the returned handle skips Python string copying, source hashing,
    ``DataMap`` dictionary allocation (when ``scalars`` / ``scalar_names`` are
    used), and repeated JIT key lookup on hot launches.
    """
    if grad_fn is not None:
        if not callable(grad_fn):
            raise TypeError(
                "grad_fn must be callable, got {}".format(type(grad_fn).__name__)
            )
        if cpu_grad_src or cuda_grad_src:
            raise ValueError(
                "grad_fn= cannot be combined with cpu_grad_src or cuda_grad_src"
            )
        if multi_grad:
            raise ValueError("grad_fn= cannot be combined with multi_grad=True")

    eff_defines = _merge_debug_define(defines, debug)
    compile_flags = _format_compile_flags(
        flags=flags,
        include_dirs=include_dirs,
        defines=eff_defines,
    )
    eff_default_data = default_data
    if debug:
        if default_data is None:
            eff_default_data = {"_jt_code_debug": 1.0}
        elif isinstance(default_data, Mapping):
            eff_default_data = dict(default_data)
            eff_default_data["_jt_code_debug"] = 1.0
        else:
            raise TypeError("compile_code default_data must be a dict[str, float]")

    eff_cpu_header = _prepend_debug_header(cpu_header, debug) if (cpu_src or cpu_grad_src) else (cpu_header or "")
    eff_cuda_header = _prepend_debug_header(cuda_header, debug) if (cuda_src or cuda_grad_src) else (cuda_header or "")

    handle = _jt().core._make_compiled_code(
        cpu_src or "",
        eff_cpu_header,
        list(cpu_grad_src) if cpu_grad_src else [],
        cuda_src or "",
        eff_cuda_header,
        list(cuda_grad_src) if cuda_grad_src else [],
        list(scalar_names) if scalar_names else [],
        backend or "",
        bool(multi_grad),
        eff_default_data,
        compile_flags,
    )
    if grad_fn is not None:
        return _CompiledCodeWithGrad(handle, grad_fn)
    return handle


def dump_code_source(var):
    """Return the expanded C++/CUDA JIT source for an unexecuted ``jt.code`` Var."""
    return _jt().core._dump_code_source(var)


def inspect_code(var):
    """Inspect the expanded JIT source and compile backend of an unexecuted ``jt.code`` Var.

    Returns a dict with keys ``"source"``, ``"compile_backend"`` (``"cpu"``,
    ``"nvrtc"``, or ``"nvcc"``), ``"nvrtc_eligible"``, and ``"nvrtc_reason"``.
    """
    source = dump_code_source(var)
    explain_fn = getattr(_jt().core, "_nvrtc_code_explain_var", None)
    if explain_fn is not None:
        backend, reason = explain_fn(var)
        backend = str(backend)
        reason = str(reason)
    elif "#define JIT_cuda 1" in source:
        backend, reason = "nvcc", ""
    else:
        backend, reason = "cpu", ""
    return {
        "source": source,
        "compile_backend": backend,
        "nvrtc_eligible": backend == "nvrtc",
        "nvrtc_reason": reason,
    }


def _normalize_dim3(spec, name):
    if isinstance(spec, int):
        return (int(spec), 1, 1)
    if isinstance(spec, (tuple, list)):
        if len(spec) == 1:
            return (int(spec[0]), 1, 1)
        if len(spec) == 2:
            return (int(spec[0]), int(spec[1]), 1)
        if len(spec) == 3:
            return (int(spec[0]), int(spec[1]), int(spec[2]))
    raise ValueError(f"{name} must be an int or 1/2/3-tuple of ints, got {spec!r}")


def _encode_scalar(spec_type, value):
    if spec_type in ("i32", "int32", "int"):
        return _SCALAR_KIND_32, struct.unpack("<I", struct.pack("<i", int(value)))[0]
    if spec_type in ("u32", "uint32", "uint"):
        return _SCALAR_KIND_32, int(value) & 0xFFFFFFFF
    if spec_type in ("f32", "float32", "float"):
        return _SCALAR_KIND_32, struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if spec_type in ("bool", "b"):
        return _SCALAR_KIND_32, 1 if bool(value) else 0
    if spec_type in ("i64", "int64", "long"):
        return _SCALAR_KIND_64, struct.unpack("<Q", struct.pack("<q", int(value)))[0]
    if spec_type in ("u64", "uint64", "size_t"):
        return _SCALAR_KIND_64, int(value) & 0xFFFFFFFFFFFFFFFF
    if spec_type in ("f64", "float64", "double"):
        return _SCALAR_KIND_64, struct.unpack("<Q", struct.pack("<d", float(value)))[0]
    raise ValueError(f"Unsupported scalar type {spec_type!r}")


def _normalize_outputs_spec(outputs):
    if (isinstance(outputs, (tuple, list)) and len(outputs) == 2
            and not (isinstance(outputs[0], (tuple, list)) and len(outputs[0]) == 2
                     and isinstance(outputs[0][0], (tuple, list)))):
        # Disambiguate single (shape, dtype) vs list of 2 [(shape0, dtype0), (shape1, dtype1)].
        shape_cand, dtype_cand = outputs
        jt = _jt()
        if isinstance(dtype_cand, str) or isinstance(dtype_cand, jt.NanoString) or (
            isinstance(shape_cand, (tuple, list, jt.NanoVector))
            and all(isinstance(d, int) for d in shape_cand)
        ):
            return [tuple(int(d) for d in shape_cand)], [dtype_cand], True
    shapes = []
    dtypes = []
    for item in outputs:
        sh, dt = item
        shapes.append(tuple(int(d) for d in sh))
        dtypes.append(dt)
    if not shapes:
        raise ValueError("compile_cuda_kernel launch requires at least one output")
    return shapes, dtypes, False


def _make_cuda_kernel_grad_fn():
    class _CudaKernelGradFn(_jt().Function):
        def __init__(self, kernel, grid, block, outputs, scalars, params, shared_mem, grad_fn):
            self._kernel = kernel
            self._grid = grid
            self._block = block
            self._outputs = outputs
            self._scalars = scalars
            self._params = params
            self._shared_mem = shared_mem
            self._grad_fn = grad_fn

        def execute(self, *inputs):
            outs = self._kernel._launch_raw(
                self._grid, self._block, list(inputs), self._outputs,
                scalars=self._scalars, params=self._params, shared_mem=self._shared_mem,
            )
            self._saved_inputs = inputs
            self._saved_outputs = outs
            return outs

        def grad(self, *grad_outputs):
            return self._grad_fn(self._saved_inputs, self._saved_outputs, *grad_outputs)

    return _CudaKernelGradFn


_CUDA_KERNEL_GRAD_FN_CLS = None


class CompiledCudaKernel:
    """In-process NVRTC-compiled CUDA kernel executed natively via ``CudaLaunchOp``.

    Executes with zero ``nvcc`` subprocess, zero Python callback / zero GIL on
    launch, and full compatibility with Jittor's async worker and CUDA Graph capture.
    """

    def __init__(self, handle_id, name, sm_arch, is_cubin, scalar_types=(), grad_fn=None):
        self._handle_id = int(handle_id)
        self.name = str(name)
        self.sm_arch = int(sm_arch)
        self.is_cubin = bool(is_cubin)
        self._scalar_types = tuple(scalar_types)
        self._grad_fn = grad_fn

    def _launch_raw(self, grid, block, inputs, outputs, *, scalars=(), params=None, shared_mem=0):
        gx, gy, gz = _normalize_dim3(grid, "grid")
        bx, by, bz = _normalize_dim3(block, "block")
        shapes, dtypes, single_output = _normalize_outputs_spec(outputs)

        in_vars = []
        for v in inputs:
            in_vars.append(v if v._storage_is_contiguous() else v.contiguous())

        jt = _jt()
        target_dev = -1
        for v in in_vars:
            vid = int(v.device_id)
            if vid >= 0:
                if target_dev >= 0 and vid != target_dev:
                    raise RuntimeError(
                        f"CompiledCudaKernel inputs span multiple CUDA devices ({target_dev} vs {vid})"
                    )
                target_dev = vid
        func_u64, ctx_u64, dev_u64 = jt.core._nvrtc_raw_kernel_func(self._handle_id, target_dev)

        param_kinds = []
        param_values = []
        if params is not None:
            for item in params:
                kind_tag, val = item
                if kind_tag == "in":
                    param_kinds.append(_PARAM_INPUT)
                    param_values.append(int(val))
                elif kind_tag == "out":
                    param_kinds.append(_PARAM_OUTPUT)
                    param_values.append(int(val))
                elif kind_tag == "null":
                    param_kinds.append(_PARAM_NULL)
                    param_values.append(0)
                else:
                    pk, pv = _encode_scalar(kind_tag, val)
                    param_kinds.append(pk)
                    param_values.append(pv)
        else:
            for i in range(len(in_vars)):
                param_kinds.append(_PARAM_INPUT)
                param_values.append(i)
            for i in range(len(shapes)):
                param_kinds.append(_PARAM_OUTPUT)
                param_values.append(i)
            for idx, sc in enumerate(scalars):
                if isinstance(sc, tuple) and len(sc) == 2 and isinstance(sc[0], str):
                    pk, pv = _encode_scalar(sc[0], sc[1])
                elif idx < len(self._scalar_types):
                    pk, pv = _encode_scalar(self._scalar_types[idx], sc)
                elif isinstance(sc, bool):
                    pk, pv = _encode_scalar("bool", sc)
                elif isinstance(sc, int):
                    pk, pv = _encode_scalar("i64", sc)
                else:
                    pk, pv = _encode_scalar("f32", sc)
                param_kinds.append(pk)
                param_values.append(pv)

        launch_config = [
            int(func_u64), 0, int(ctx_u64),
            gx, gy, gz, bx, by, bz, int(shared_mem),
            0, 1, 0, 1, int(dev_u64),
        ]
        outs = jt.core.ops.cuda_launch(
            shapes, dtypes, in_vars, launch_config, param_kinds, param_values, []
        )
        return outs[0] if single_output else outs

    def __call__(self, grid, block, inputs=(), outputs=(), *, scalars=(), params=None, shared_mem=0):
        inputs_list = list(inputs)
        if self._grad_fn is not None and not _jt().flags.no_grad:
            from jittor._runtime.core_api import _output_requires_grad
            if inputs_list and _output_requires_grad(*inputs_list):
                global _CUDA_KERNEL_GRAD_FN_CLS
                if _CUDA_KERNEL_GRAD_FN_CLS is None:
                    _CUDA_KERNEL_GRAD_FN_CLS = _make_cuda_kernel_grad_fn()
                fn = _CUDA_KERNEL_GRAD_FN_CLS(
                    self, grid, block, outputs, scalars, params, shared_mem, self._grad_fn
                )
                return fn(*inputs_list)
        return self._launch_raw(
            grid, block, inputs_list, outputs,
            scalars=scalars, params=params, shared_mem=shared_mem,
        )


def compile_cuda_kernel(
    source,
    name,
    *,
    options=(),
    scalar_types=(),
    grad_fn=None,
    prelude=True,
):
    """Compile a pure-device CUDA ``__global__`` kernel in-process via NVRTC.

    Returns a :class:`CompiledCudaKernel` callable backed by ``CudaLaunchOp``
    with disk-cached CUBINs and zero ``nvcc`` invocation.
    """
    handle_id, sm_arch, is_cubin = _jt().core._nvrtc_compile_raw_kernel(
        str(source), str(name), [str(o) for o in options], bool(prelude)
    )
    return CompiledCudaKernel(
        handle_id=handle_id,
        name=name,
        sm_arch=sm_arch,
        is_cubin=is_cubin,
        scalar_types=scalar_types,
        grad_fn=grad_fn,
    )


__all__ = (
    "CompiledCudaKernel",
    "NamedOutputs",
    "compile_code",
    "compile_cuda_kernel",
    "dump_code_source",
    "inspect_code",
)
