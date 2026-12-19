"""Native external kernels with executor-owned buffers and explicit outputs.

Optional compilers are imported only when their frontend is used. Kernel bodies
remain ordinary Triton/TileLang programs; they do not receive Jittor Vars.
"""
from dataclasses import dataclass
from numbers import Integral

import jittor as jt

__all__ = [
    "TensorSpec", "BoundOutput", "call", "triton_call", "prepare_triton_call",
    "storage_window", "InitializedOutput", "cublas_linear", "prepare_bf16_linear",
    "prepared_bf16_linear_bytes", "tilelang_call", "batch_triton_launches",
    "copy_prefix_async",
    "has_acl_fused_infer_attention", "acl_fused_infer_attention",
    "acl_paged_incre_flash_attention", "acl_incre_flash_attention",
    "acl_rotary_position_embedding", "acl_fused_qk_norm_rope",
    "acl_adaln_ops", "acl_kv_cache_scatter_5d", "acl_kv_cache_scatter_4d",
]


@dataclass(frozen=True)
class TensorSpec:
    """A fresh, contiguous output; its device is inherited from the inputs."""
    shape: tuple
    dtype: str = "float32"

    def __post_init__(self):
        shape = tuple(self.shape)
        if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in shape):
            raise ValueError("TensorSpec requires concrete nonnegative dimensions")
        object.__setattr__(self, "shape", tuple(int(n) for n in shape))
        object.__setattr__(self, "dtype", str(self.dtype))


@dataclass(frozen=True)
class BoundOutput:
    """Existing contiguous CUDA storage written by an inference kernel."""

    buffer: jt.Var


@dataclass(frozen=True)
class InitializedOutput:
    """A fresh Triton output copied from a contiguous, read-only CUDA tensor."""

    initial: jt.Var

    def _source(self):
        if not isinstance(self.initial, jt.Var):
            raise TypeError("InitializedOutput requires a Jittor Var")
        if not self.initial._storage_is_contiguous():
            raise ValueError("InitializedOutput requires contiguous storage")
        return self.initial


def _has_nvidia_cuda():
    # Other accelerator providers also set has_cuda for compatibility.
    return jt.has_cuda and jt.compiler.is_cuda


class _Buffer:
    """One launch's zero-copy view, valid only on the supplied execution stream."""
    def __init__(self, info, device, stream):
        self._ptr, self.shape, self._strides, self.dtype, self._capsule = info
        self.device = device
        self.stream = stream

    def data_ptr(self):
        return self._ptr

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def __dlpack_device__(self):
        return (2 if self.device[0] == "cuda" else 1, self.device[1])

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        if copy:
            raise BufferError("kernel buffers cannot be copied during launch")
        if dl_device is not None and tuple(dl_device) != self.__dlpack_device__():
            raise BufferError("kernel buffers cannot change device during launch")
        # No cross-stream consumers inside a callback: all work must be ordered
        # on the executor's stream. DLPack uses 1 for the null CUDA stream.
        if self.device[0] == "cuda" and stream not in (-1, self.stream or 1):
            raise BufferError("consume kernel buffers on the supplied Jittor stream")
        if self._capsule is None:
            raise BufferError("kernel buffer DLPack capsule has already been consumed")
        capsule = self._capsule
        self._capsule = None
        if isinstance(capsule, tuple):
            scope_capsule, is_output, index = capsule
            return jt.core._kernel_buffer_dlpack(scope_capsule, bool(is_output), index)
        return capsule


@dataclass(frozen=True)
class _Launch:
    inputs: tuple
    outputs: tuple
    device: tuple
    stream: int


def call(launch, *inputs, outputs, backend="cuda"):
    """Schedule ``launch(context)`` as a native graph node.

    ``context.inputs`` are read-only and ``context.outputs`` must all be written.
    Both contain pointer/shape/stride/dtype and lazy DLPack views of
    executor-owned memory. Enqueue work on ``context.stream`` only; do not retain
    these views, reenter Jittor, or mutate inputs. In-place/alias outputs are not
    supported. Use ``jt.Function`` to supply the mathematical backward; missing
    derivatives raise an error instead of silently returning zero.
    """
    if not callable(launch):
        raise TypeError("launch must be callable")
    if not all(isinstance(x, jt.Var) for x in inputs):
        raise TypeError("kernel inputs must be Jittor Vars")
    single = isinstance(outputs, TensorSpec)
    specs = (outputs,) if single else tuple(outputs)
    if not specs or not all(isinstance(x, TensorSpec) for x in specs):
        raise TypeError("outputs must be a TensorSpec or a nonempty sequence of TensorSpecs")
    if backend not in ("cpu", "cuda"):
        raise ValueError("only cpu and cuda kernel execution is currently supported")
    jt.graph_replay_barrier("external kernel callbacks require ordinary execution")

    def execute(ins, outs, kind, index, stream):
        device = (kind, index)
        launch(_Launch(tuple(_Buffer(x, device, stream) for x in ins),
                       tuple(_Buffer(x, device, stream) for x in outs), device, stream))

    result = jt.ops.external_kernel([x.shape for x in specs], [x.dtype for x in specs],
                                    list(inputs), execute, backend)
    return result[0] if single else tuple(result)


def _arguments(args):
    inputs, outputs, slots = [], [], []
    for arg in args:
        if isinstance(arg, jt.Var):
            slots.append(("input", len(inputs)))
            inputs.append(arg)
        elif isinstance(arg, TensorSpec):
            slots.append(("output", len(outputs)))
            outputs.append(arg)
        elif arg is None or isinstance(arg, (bool, int, float)):
            slots.append(("scalar", arg))
        else:
            raise TypeError("kernel arguments must be Vars, TensorSpecs, or scalar values")
    if not outputs:
        raise ValueError("declare at least one output argument with TensorSpec")

    def bind(context):
        return [context.inputs[value] if kind == "input" else
                context.outputs[value] if kind == "output" else value for kind, value in slots]
    return inputs, outputs, bind


_triton_dispatcher = None
_tilelang_dispatcher = None


def triton_call(kernel, *args, grid, **kwargs):
    """Call an upstream ``@triton.jit`` or ``@triton.autotune`` kernel natively.

    Positional arguments describe the kernel ABI; keyword arguments contain
    constexpr values and Triton compiler options. Upstream specialization and
    persistent compilation caching are preserved without requiring PyTorch.
    Launches execute directly in C++ via ``cuLaunchKernel`` on Jittor's compute
    stream, enabling ``async_execution``, CUDA Graph capture/replay
    (``jt.graph_replay`` / ``jt.capture_step``), and global scratch workspaces.

    ``TensorSpec`` allocates a fresh output (works for both training inside
    ``jt.Function`` and inference). ``BoundOutput`` updates existing contiguous
    CUDA storage in inference mode with reader-ordered writes.
    ``InitializedOutput`` copies a contiguous CUDA input into a fresh output
    before launch. Make strided inputs contiguous explicitly.
    """
    global _triton_dispatcher
    fn = _triton_dispatcher
    if fn is None:
        from .triton import _native_triton_call as fn
        _triton_dispatcher = fn
    return fn(kernel, args, grid, kwargs)


def prepare_triton_call(kernel, *args, grid, align_16=False, **options):
    """Prepare one fixed-shape CUDA inference launch before graph recording.

    Supply contiguous CUDA tensors, scalars and outputs declared with
    ``TensorSpec`` or ``BoundOutput``. Reusable launches do not support
    ``InitializedOutput``. Use ``triton_call`` for that case. The returned
    callable accepts tensors only, in the order listed by its ``input_names``.
    It retains the grid, scalar arguments, output contracts and device, while
    each call binds the current input and BoundOutput buffers. Use a separate
    plan when shapes or scalar values change. Opt in to ``align_16`` only when
    the pointers always satisfy 16-byte alignment. The executor checks them.
    """
    from .triton import _prepare_triton_launch

    return _prepare_triton_launch(kernel, *args, grid=grid, align_16=align_16, **options)


def storage_window(tensor):
    """Alias the physical span of a materialized, positive-stride CUDA view.

    Intended for inference kernels that explicitly apply the original element
    strides. The flat span includes gaps. Read and write only the elements
    owned by the original tensor. Bind writable spans using ``BoundOutput``
    and keep their owners alive through replay. Requires no_grad.
    """
    if not isinstance(tensor, jt.Var):
        raise TypeError("storage_window requires a Jittor Var")
    return tensor._physical_storage_window()


def cublas_linear(x, weight):
    """Run a dense BF16 inference projection with cuBLAS and FP32 accumulation.

    This explicit CUDA route uses GemmEx at every batch size, including small
    batches where linear normally selects a specialized matrix-vector kernel.
    Keeping the projection algorithm fixed avoids switching reduction order
    between inference runtimes. Inputs are contiguous matrices of shape
    (rows, inner) and (columns, inner), with no bias or gradient tracking.
    """
    from jittor.backends.cuda.kernels.cublas.direct_linear import project

    return project(x, weight)


def prepared_bf16_linear_bytes(out_features, in_features):
    """Additional CUDA layout bytes for a weight, without allocating storage."""
    if any(not isinstance(x, Integral) or isinstance(x, bool) or x <= 0
           for x in (out_features, in_features)):
        raise ValueError("Expected positive integer dimensions")
    n, k = int(out_features), int(in_features)
    if n % 8 or k % 128 or n*k > 2**31 - 1:
        raise ValueError("Expected out divisible by 8, inner divisible by 128 and int32 addressing")
    # Use the original matrix on shapes prone to split reductions.
    if n < 2048 or min(n, k) > 4096:
        return 0
    # 384 payload words and one correction header per 8 x 128 tile.
    return (n*k//1024) * 385 * 4


def prepare_bf16_linear(weight, *, vector_lanes=None):
    """Prepare a read-only (out, inner) BF16 CUDA weight for repeated inference.

    Both dimensions must be positive, with out divisible by 8 and inner by
    128. Prepare outside CUDA Graph and step capture under no_grad. Packing
    synchronizes the device once. Both matrices must be contiguous with
    4-byte aligned addresses. All CUDA compilation targets in cuda_archs
    must be SM80 or newer because the JIT emits BF16 MMA for each target.
    The callable computes x @ weight.T. For 2..8 rows, at least 2048
    outputs and min(out, inner) <= 4096, it uses a packed layout with a
    single FP32 tensor-core reduction. For one row, setting vector_lanes
    to 16 or 32 selects that many interleaved FP32 sums followed by a
    halving tree. The default (None) and other shapes use cuBLAS. All
    weight bits are preserved. Vendor kernels may use other reduction
    orders. Select a lane count only after verifying the target workload.
    The extra_bytes property reports the additional storage, which is zero
    for ineligible weights. The original matrix supplies outliers. Rebuild
    the callable after weight changes, including external storage writes
    that bypass Jittor's version counter.
    """
    from jittor.backends.cuda.kernels.cublas.prepared_linear import PreparedBF16Linear

    return PreparedBF16Linear(weight, vector_lanes=vector_lanes)


def tilelang_call(kernel, *args):
    """Call a compiled TileLang TVM-FFI kernel natively with explicit outputs.

    Compile with ``execution_backend='tvm_ffi'`` and ``out_idx=[]`` so Jittor,
    rather than the compiler's Torch wrapper, owns output buffer allocation.
    Executes directly via TVM-FFI's C ABI on Jittor's compute stream, enabling
    ``async_execution`` and CUDA Graph capture/replay.
    """
    global _tilelang_dispatcher
    fn = _tilelang_dispatcher
    if fn is None:
        from .tilelang import _native_tilelang_call as fn
        _tilelang_dispatcher = fn
    return fn(kernel, args)


def batch_triton_launches(kernels, *, allow_strided=False):
    """Group ordinary launches of the selected Triton kernels in eager mode.

    A scope submits its launches in order on exit. Flush it before reading
    the affected values, creating dependent Jittor operations, or changing
    devices. Set allow_strided only for kernels that use physical strides.
    """
    from jittor.compat.triton import batch_launches

    return batch_launches(kernels, allow_strided=allow_strided)


_ACL_KV_COPY_PROG = [None]
_ACL_KV_COPY_PROG_TOK = [None]
_ACL_KV_PUT_PROG = [None]


def copy_prefix_async(dst, src):
    """Copy contiguous prefix elements from ``src`` into ``dst`` asynchronously on the compute stream."""
    fn = getattr(jt.core, "_copy_prefix_async", None)
    if fn is None:
        return False
    fn(dst, src)
    return True


def has_acl_fused_infer_attention():
    """Return whether the current Ascend 910B device supports FusedInferAttention."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    from jittor.backends.acl.kernels._soc import kernel_available, soc_name
    return soc_name().startswith("Ascend910B") and kernel_available("FusedInferAttention")


def acl_fused_infer_attention(*args, **kwargs):
    """Construct an ACL FusedInferAttention operator instance."""
    from jittor.backends.acl.kernels.ops.flashattention_op import FusedInferAttentionACL
    return FusedInferAttentionACL(*args, **kwargs)


def acl_paged_incre_flash_attention(*args, **kwargs):
    """Construct an ACL paged IncreFlashAttention operator instance."""
    from jittor.backends.acl.kernels.ops.flashattention_op import PagedIncreFlashAttentionACL
    return PagedIncreFlashAttentionACL(*args, **kwargs)


def acl_incre_flash_attention(*args, **kwargs):
    """Construct an ACL IncreFlashAttention operator instance."""
    from jittor.backends.acl.kernels.ops.flashattention_op import IncreFlashAttentionACL
    return IncreFlashAttentionACL(*args, **kwargs)


def acl_rotary_position_embedding(*args, **kwargs):
    """Construct an ACL RotaryPositionEmbedding operator instance."""
    from jittor.backends.acl.kernels.ops.rope_op import RotaryPositionEmbeddingACL
    return RotaryPositionEmbeddingACL(*args, **kwargs)


def acl_fused_qk_norm_rope(*args, **kwargs):
    """Invoke fused Ascend C QK RMSNorm + partial NeoX RoPE when supported."""
    from jittor.backends.acl.kernels.ops.qk_norm_rope_op import fused_qk_norm_rope_acl
    return fused_qk_norm_rope_acl(*args, **kwargs)


def acl_adaln_ops():
    """Return ``(indexed_gate, rms_norm_indexed_scale_shift, indexed_gate_rms_norm_scale_shift)`` ACL callables."""
    from jittor.backends.acl.kernels.ops.adaln_op import (
        indexed_gate_acl,
        rms_norm_indexed_scale_shift_acl,
        indexed_gate_rms_norm_scale_shift_acl,
    )
    return (indexed_gate_acl, rms_norm_indexed_scale_shift_acl, indexed_gate_rms_norm_scale_shift_acl)


def acl_kv_cache_scatter_5d(kv_cache, slot_mapping, key, value, *, emit_token=False):
    """In-place 5D paged KV cache update via ACL IndexCopy/ReshapeAndCache."""
    from jittor.backends.acl.kernels.ops._code import acl_emit, acl_program
    if emit_token:
        prog = _ACL_KV_COPY_PROG_TOK[0]
        if prog is None:
            prog = acl_program("IndexCopy", 4, 2)
            _ACL_KV_COPY_PROG_TOK[0] = prog
        return acl_emit(
            prog,
            [kv_cache, slot_mapping.contiguous(), key.contiguous(), value.contiguous()],
            outputs=[kv_cache, jt.empty((1,), "int8")],
        )
    prog = _ACL_KV_COPY_PROG[0]
    if prog is None:
        prog = acl_program("IndexCopy", 4, 1)
        _ACL_KV_COPY_PROG[0] = prog
    return acl_emit(
        prog,
        [kv_cache, slot_mapping.contiguous(), key.contiguous(), value.contiguous()],
        outputs=[kv_cache],
    )[0]


def acl_kv_cache_scatter_4d(kv_cache, rows, b_idx, h_idx, o_idx):
    """In-place 4D paged KV cache update via ACL IndexPutImpl."""
    from jittor.backends.acl.kernels.ops._code import acl_emit, acl_program
    prog = _ACL_KV_PUT_PROG[0]
    if prog is None:
        prog = acl_program("IndexPutImpl", 5, 1)
        _ACL_KV_PUT_PROG[0] = prog
    return acl_emit(prog, [kv_cache, rows.contiguous(), b_idx, h_idx, o_idx], outputs=[kv_cache])[0]
