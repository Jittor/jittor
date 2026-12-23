"""Public zero-copy ``jt.code`` handle and in-process NVRTC CUDA kernel APIs."""

import struct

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
):
    """Pre-intern and compile a reusable zero-copy ``jt.code`` handle.

    Calling the returned handle skips Python string copying, source hashing,
    ``DataMap`` dictionary allocation (when ``scalars`` / ``scalar_names`` are
    used), and repeated JIT key lookup on hot launches. Pass one shape and
    dtype for a single Var, or sequences of shapes and dtypes for a tuple.
    """
    return _jt().core._make_compiled_code(
        cpu_src or "",
        cpu_header or "",
        list(cpu_grad_src) if cpu_grad_src else [],
        cuda_src or "",
        cuda_header or "",
        list(cuda_grad_src) if cuda_grad_src else [],
        list(scalar_names) if scalar_names else [],
        backend or "",
        bool(multi_grad),
    )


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
    on Linux builds with CUDA and NVRTC. Other builds expose the same API
    and raise a runtime error when compilation is requested. The kernel uses
    disk-cached CUBINs and zero ``nvcc`` invocation.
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


__all__ = ("CompiledCudaKernel", "compile_code", "compile_cuda_kernel")
