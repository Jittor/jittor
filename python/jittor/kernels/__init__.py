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
    "AsyncHostArrayView", "AsyncHostFetch", "fetch_async", "indexed_write_",
    "acl_copy_h2d_async", "acl_copy_d2h_async",
    "acl_fp8_e4m3_to_bf16", "acl_fp8_e4m3_to_w8a16_asym",
    "has_acl_fused_infer_attention", "acl_fused_infer_attention",
    "has_acl_varlen_attention", "acl_varlen_attention",
    "has_acl_apply_rotary_emb", "acl_apply_rotary_emb",
    "acl_flash_attention",
    "has_acl_lightning_indexer", "acl_lightning_indexer",
    "has_acl_sparse_flash_attention", "acl_sparse_flash_attention",
    "acl_paged_incre_flash_attention", "acl_incre_flash_attention",
    "acl_rotary_position_embedding",
    "acl_pack_linear_weight", "acl_packed_linear",
    "acl_pack_int8_weight_nz", "acl_weight_quant_matmul_nz",
    "has_acl_mc2", "acl_bf16_matmul_all_reduce", "acl_w8a16_nz_matmul_all_reduce",
    "has_acl_moe", "acl_moe_gating_topk_softmax",
    "acl_pack_moe_weights_nz", "acl_pack_fp8_moe_weights_nz", "acl_unpack_bf16_moe_weights_nz",
    "acl_fused_moe_bf16_nz", "acl_fused_moe_w8a8_nz", "acl_moe_add_gated_shared",
    "GdnPrefillPlan", "acl_gdn_build_prefill_plan",
    "acl_gdn_decode_fused", "acl_gdn_prefill_chunked", "acl_gdn_mixed_forward",
    "acl_rms_norm", "acl_gemma_rms_norm", "acl_swiglu",
    "fused_linear_cross_entropy",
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




def copy_prefix_async(dst, src):
    """Copy contiguous prefix elements from ``src`` into ``dst`` asynchronously on the compute stream."""
    fn = getattr(jt.core, "_copy_prefix_async", None)
    if fn is None:
        return False
    fn(dst, src)
    return True


from .host_transfer import (  # noqa: E402
    AsyncHostArrayView,
    AsyncHostFetch,
    fetch_async,
    indexed_write_,
)


def acl_copy_h2d_async(dst, src, dst_byte_offset=0):
    """Copy C-contiguous host buffer into an ACL Var via a pinned host ring.

    Returns True if submitted asynchronously on the ACL compute stream, or
    False when the fast path declines so the caller may fall back cleanly.
    """
    fn = getattr(jt.core, "_acl_copy_h2d_async", None)
    if fn is None:
        return False
    return bool(fn(dst, src, int(dst_byte_offset)))


def acl_copy_d2h_async(src):
    """Submit a 2-stream ACL async D2H copy of a small contiguous Var (<= 4096 B).

    Returns a thread-safe handle with ``wait_bytes()``, ``query()``, and
    ``release()`` methods (bypassing Jittor graph locks), or None if declined.
    """
    fn = getattr(jt.core, "_acl_copy_d2h_async", None)
    if fn is None:
        return None
    return fn(src)


def acl_fp8_e4m3_to_bf16(w_u8, scale, block_size=(128, 128)):
    """Vectorized on-NPU blockwise FP8 E4M3FN -> BF16 weight conversion."""
    from jittor.backends.acl.inference import fp8_e4m3_to_bf16
    return fp8_e4m3_to_bf16(w_u8, scale, block_size=block_size)


def acl_fp8_e4m3_to_w8a16_asym(w_u8, scale, block_size=(128, 128)):
    """Vectorized on-NPU blockwise FP8 E4M3FN -> per-channel asymmetric INT8."""
    from jittor.backends.acl.inference import fp8_e4m3_to_w8a16_asym
    return fp8_e4m3_to_w8a16_asym(w_u8, scale, block_size=block_size)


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


def has_acl_varlen_attention():
    """Return whether Ascend 910B non-causal packed varlen attention is available."""
    return has_acl_fused_infer_attention()


def acl_varlen_attention(query, key, value, cu_seqlens_q, cu_seqlens_k, *, scale=None):
    """Non-causal packed variable-length attention on Ascend 910B (supports D=72..128)."""
    from jittor.backends.acl.kernels.ops.flashattention_op import acl_varlen_attention as _impl
    return _impl(query, key, value, cu_seqlens_q, cu_seqlens_k, scale=scale)


def has_acl_apply_rotary_emb():
    """Return whether Ascend 910B fused ViT rotary embedding is available."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    from jittor.backends.acl.kernels.ops.vit_rope_op import has_acl_apply_rotary_emb as _impl
    return _impl()


def acl_apply_rotary_emb(x, cos, sin, *, interleaved=False, pad_to=0):
    """Fused non-interleaved rotary embedding for arbitrary even dim (incl. D=72)."""
    from jittor.backends.acl.kernels.ops.vit_rope_op import acl_apply_rotary_emb as _impl
    return _impl(x, cos, sin, interleaved=interleaved, pad_to=pad_to)


def acl_flash_attention(*args, **kwargs):
    """Construct an ACL FlashAttentionScoreV2 operator instance."""
    from jittor.backends.acl.kernels.ops.flashattention_op import FlashAttentionACL
    return FlashAttentionACL(*args, **kwargs)


def has_acl_lightning_indexer():
    """Return whether the active Ascend runtime provides CANN LightningIndexer."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    from jittor.backends.acl.kernels._soc import optional_aclnn_available, soc_name
    return (
        soc_name().startswith("Ascend910B")
        and optional_aclnn_available("aclnnLightningIndexerGetWorkspaceSize")
        and optional_aclnn_available("aclnnLightningIndexer")
    )


def acl_lightning_indexer(*args, **kwargs):
    """Construct an ACL LightningIndexer operator instance."""
    from jittor.backends.acl.kernels.ops.flashattention_op import LightningIndexerACL
    return LightningIndexerACL(*args, **kwargs)


def has_acl_sparse_flash_attention():
    """Return whether the active Ascend runtime provides CANN SparseFlashAttention."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    from jittor.backends.acl.kernels._soc import optional_aclnn_available, soc_name
    return (
        soc_name().startswith("Ascend910B")
        and optional_aclnn_available("aclnnSparseFlashAttentionGetWorkspaceSize")
        and optional_aclnn_available("aclnnSparseFlashAttention")
    )


def acl_sparse_flash_attention(*args, **kwargs):
    """Construct an ACL SparseFlashAttention operator instance."""
    from jittor.backends.acl.kernels.ops.flashattention_op import SparseFlashAttentionACL
    return SparseFlashAttentionACL(*args, **kwargs)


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


def acl_pack_linear_weight(weight):
    """Pack a 2D BF16/FP16 weight into ACL FRACTAL_NZ layout."""
    from jittor.backends.acl.inference import pack_linear_weight
    return pack_linear_weight(weight)


def acl_packed_linear(x, packed_weight, in_features, out_features, bias=None):
    """Run ACL linear GEMM against a FRACTAL_NZ packed weight."""
    from jittor.backends.acl.inference import packed_linear
    return packed_linear(x, packed_weight, in_features, out_features, bias=bias)


def acl_pack_int8_weight_nz(weight):
    """Pack a 2D INT8 [out_features, in_features] weight into FRACTAL_NZ."""
    from jittor.backends.acl.kernels.ops.matmul_op import pack_int8_weight_nz
    return pack_int8_weight_nz(weight)


def acl_weight_quant_matmul_nz(x, packed_weight, antiquant_scale, antiquant_offset=None, out_features=None):
    """Run ACL W8A16 per-channel GEMM with FRACTAL_NZ INT8 weight."""
    from jittor.backends.acl.kernels.ops.matmul_op import weight_quant_matmul_nz
    return weight_quant_matmul_nz(
        x, packed_weight, antiquant_scale,
        antiquant_offset=antiquant_offset, out_features=out_features,
    )


def has_acl_mc2():
    """Return whether Ascend 910B CANN MC2 Matmul+AllReduce ops are available."""
    from jittor.backends.acl.kernels.ops.mc2_op import has_acl_mc2 as _has_acl_mc2
    return _has_acl_mc2()


def acl_bf16_matmul_all_reduce(x, w_nd, out_features, group_id=0):
    """Run fused BF16 Matmul + HCCL AllReduce via CANN MC2."""
    from jittor.backends.acl.kernels.ops.mc2_op import acl_bf16_matmul_all_reduce as _fn
    return _fn(x, w_nd, out_features, group_id=group_id)


def acl_w8a16_nz_matmul_all_reduce(x, w_i8_nz, scale, offset, out_features, group_id=0):
    """Run fused W8A16 FRACTAL_NZ Matmul + HCCL AllReduce via CANN MC2."""
    from jittor.backends.acl.kernels.ops.mc2_op import acl_w8a16_nz_matmul_all_reduce as _fn
    return _fn(x, w_i8_nz, scale, offset, out_features, group_id=group_id)


def has_acl_moe():
    """Return whether Ascend 910B CANN MoE BF16_NZ operators are available."""
    from jittor.backends.acl.kernels.ops.moe_op import has_acl_moe as _fn
    return _fn()


def has_acl_moe_w8a8():
    """Return whether Ascend 910B CANN MoE W8A8_NZ operators are available."""
    from jittor.backends.acl.kernels.ops.moe_op import has_acl_moe_w8a8 as _fn
    return _fn()


def has_acl_w8a8_linear():
    """Return whether Ascend 910B dynamic W8A8 FRACTAL_NZ linear ops are available."""
    from jittor.backends.acl.kernels.ops.quant_linear_op import has_acl_w8a8_linear as _fn
    return _fn()


def has_acl_w8a16_linear():
    """Return whether Ascend 910B W8A16 FRACTAL_NZ linear op is available."""
    from jittor.backends.acl.kernels.ops.quant_linear_op import has_acl_w8a16_linear as _fn
    return _fn()


def acl_dynamic_quant(x):
    """Per-token symmetric dynamic INT8 quantization via CANN ``aclnnDynamicQuant``."""
    from jittor.backends.acl.kernels.ops.quant_linear_op import acl_dynamic_quant as _fn
    return _fn(x)


def acl_pack_linear_int8_nz(weight, *, scale_dtype="bfloat16", chunk_rows=4096):
    """Quantize and pack a 2D BF16 weight [N, K] into INT8 FRACTAL_NZ on device."""
    from jittor.backends.acl.kernels.ops.quant_linear_op import acl_pack_linear_int8_nz as _fn
    return _fn(weight, scale_dtype=scale_dtype, chunk_rows=chunk_rows)


def acl_int8_linear_nz(
    x,
    weight_nz,
    weight_scale,
    in_features,
    out_features,
    bias=None,
    *,
    mode="auto",
    w8a16_max_m=64,
):
    """Run BF16 linear GEMM against an INT8 FRACTAL_NZ weight (hybrid W8A16/W8A8)."""
    from jittor.backends.acl.kernels.ops.quant_linear_op import acl_int8_linear_nz as _fn
    return _fn(
        x, weight_nz, weight_scale, in_features, out_features,
        bias=bias, mode=mode, w8a16_max_m=w8a16_max_m,
    )


def acl_moe_gating_topk_softmax(logits, top_k, renormalize=True):
    """Run CANN fused softmax + top-k + optional renormalization router."""
    from jittor.backends.acl.kernels.ops.moe_op import acl_moe_gating_topk_softmax as _fn
    return _fn(logits, top_k, renormalize=renormalize)


def acl_pack_moe_weights_nz(w_bf_enk, mode="bf16_nz", chunk_experts=64, scale_dtype="bfloat16"):
    """Pack native BF16 expert weights [E, N, K] into 5D FRACTAL_NZ layout."""
    from jittor.backends.acl.kernels.ops.moe_op import acl_pack_moe_weights_nz as _fn
    return _fn(w_bf_enk, mode=mode, chunk_experts=chunk_experts, scale_dtype=scale_dtype)


def acl_pack_fp8_moe_weights_nz(
    w_u8_enk, scale_inv, mode="bf16_nz", block_size=(128, 128), chunk_experts=32, scale_dtype="bfloat16"
):
    """Convert block-FP8 expert weights [E, N, K] into 5D FRACTAL_NZ layout."""
    from jittor.backends.acl.kernels.ops.moe_op import acl_pack_fp8_moe_weights_nz as _fn
    return _fn(
        w_u8_enk, scale_inv, mode=mode, block_size=block_size,
        chunk_experts=chunk_experts, scale_dtype=scale_dtype,
    )


def acl_unpack_bf16_moe_weights_nz(w_nz, num_experts, out_features, in_features):
    """Exact bit-for-bit inverse of ``acl_pack_moe_weights_nz(..., mode='bf16_nz')``."""
    from jittor.backends.acl.kernels.ops.moe_op import acl_unpack_bf16_moe_weights_nz as _fn
    return _fn(w_nz, num_experts, out_features, in_features)


def acl_fused_moe_bf16_nz(x, w13_nz, w2_nz, topk_weights, topk_ids, num_experts, intermediate_size):
    """Run single-dispatch CANN BF16_NZ FusedMoE."""
    from jittor.backends.acl.kernels.ops.moe_op import acl_fused_moe_bf16_nz as _fn
    return _fn(x, w13_nz, w2_nz, topk_weights, topk_ids, num_experts, intermediate_size)


def acl_fused_moe_w8a8_nz(
    x, w13_i8_nz, w13_sc, w2_i8_nz, w2_sc_bf16, topk_weights, topk_ids, num_experts, intermediate_size
):
    """Run single-dispatch CANN W8A8_NZ FusedMoE."""
    from jittor.backends.acl.kernels.ops.moe_op import acl_fused_moe_w8a8_nz as _fn
    return _fn(
        x, w13_i8_nz, w13_sc, w2_i8_nz, w2_sc_bf16,
        topk_weights, topk_ids, num_experts, intermediate_size,
    )


def acl_moe_add_gated_shared(routed, shared, gate_logit):
    """Run fused BF16 ``routed + sigmoid(gate_logit) * shared`` AscendC kernel."""
    from jittor.backends.acl.kernels.ops.moe_op import acl_moe_add_gated_shared as _fn
    return _fn(routed, shared, gate_logit)


def acl_gdn_build_prefill_plan(cu_seqlens, state_idx_list, has_init_list):
    """Build reusable chunk/tile metadata for :func:`acl_gdn_prefill_chunked`."""
    from jittor.backends.acl.kernels.ops.gdn_op import acl_gdn_build_prefill_plan as _fn
    return _fn(cu_seqlens, state_idx_list, has_init_list)


def acl_gdn_decode_fused(*args, **kwargs):
    """Run 2-kernel fused AscendC Gated DeltaNet decode."""
    from jittor.backends.acl.kernels.ops.gdn_op import acl_gdn_decode_fused as _fn
    return _fn(*args, **kwargs)


def acl_gdn_prefill_chunked(*args, **kwargs):
    """Run chunked WY AscendC + MIX Cube Gated DeltaNet prefill."""
    from jittor.backends.acl.kernels.ops.gdn_op import acl_gdn_prefill_chunked as _fn
    return _fn(*args, **kwargs)


def acl_gdn_mixed_forward(*args, **kwargs):
    """Run zero-copy mixed decode+prefill AscendC Gated DeltaNet forward."""
    from jittor.backends.acl.kernels.ops.gdn_op import acl_gdn_mixed_forward as _fn
    return _fn(*args, **kwargs)


def __getattr__(name):
    if name == "GdnPrefillPlan":
        from jittor.backends.acl.kernels.ops.gdn_op import GdnPrefillPlan
        return GdnPrefillPlan
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def acl_rms_norm(x, weight, eps=1e-6, residual=None):
    """Run native ACL RmsNorm (or fused AddRmsNorm when residual is provided)."""
    from jittor.backends.acl.kernels.ops.norms_op import GroupedAddRmsNormACL, RmsNormACL
    if residual is None:
        return RmsNormACL._fast_call(x, weight, float(eps))
    return GroupedAddRmsNormACL()(x, residual, weight, float(eps))


def acl_gemma_rms_norm(x, weight, eps=1e-6, residual=None):
    """Run native ACL GemmaRmsNorm (optionally fused with residual add)."""
    from jittor.backends.acl.kernels.ops.norms_op import gemma_rms_norm_acl
    return gemma_rms_norm_acl(x, weight, eps=eps, residual=residual)


def acl_swiglu(x, dim=-1):
    """Run native ACL SwiGLU (silu(x[..., :d]) * x[..., d:]) along ``dim``."""
    from jittor.backends.acl.kernels.ops.silu_op import SwiGluACL
    return SwiGluACL()(x, dim=dim)


def fused_linear_cross_entropy(hidden, weight, target, *, bias=None,
                               ignore_index=-100, reduction="mean",
                               chunk_size=1024):
    """Explicit opt-in chunked Linear + Cross-Entropy without full logits materialization."""
    from jittor.backends.acl.kernels.ops.fused_linear_ce import (
        fused_linear_cross_entropy as _fused_linear_cross_entropy,
    )
    return _fused_linear_cross_entropy(
        hidden, weight, target, bias=bias, ignore_index=ignore_index,
        reduction=reduction, chunk_size=chunk_size,
    )
