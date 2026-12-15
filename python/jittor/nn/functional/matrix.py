"""Matrix multiplication and bilinear neural-network operations."""

from math import prod

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
from jittor._runtime import dispatch as _matrix_dispatch
from jittor._runtime.dispatch import native_rule, register_kernel, select_kernel
from jittor._runtime.backend_libraries import get_library_ops
from ._amp import prefers_half as _amp_retypes_output_to_half


#: The AMP register the generic ``(a * b).sum(axis)`` contraction runs under.
#:
#: ``keep_reduce`` is what keeps the *output* at the operands' dtype: without it
#: ``reduce_dtype_infer`` widens any float reduce to float32, and a float16
#: matmul would hand back float32.
#:
#: ``reduce16_no_fp32_acc`` used to be set beside it, and that bit is a
#: different question -- it switches off the float32 *intermediate* in
#: ``ReduceOp``'s constructor (``src/ops/reduce_op.cc:256``), so the K-long
#: contraction was summed in float16/bfloat16 with nothing to compensate it.
#: cuBLAS never does that: ``cublas_compute_type.h`` asks for
#: ``CUBLAS_COMPUTE_32F`` for both half types, and
#: ``src/runtime/float32_precision.h`` writes the rule down as "float16 and
#: bfloat16 always accumulate in float32". So the same product was computed two
#: ways depending only on whether a cuBLAS relay happened to take it -- on CPU,
#: where it never does, a 128x512x128 float16 product was 1.674e-1 from the
#: exact value against real torch 2.13's 7.759e-3, and bfloat16 was 1.242
#: against 6.175e-2. Both are ~21x, and it grows with K.
#:
#: Dropping the bit costs a float32 buffer for the contracted operand. That is
#: the already-slow fallback path; the accelerated relays never reach here.
def _contraction_scope(fp32_output=False, half_operands=False):
    """``flag_scope`` for the generic contraction. One spelling, three callers."""
    if fp32_output:
        # Keep the BF16 operands in the native Binary graph. Widening them
        # before multiplication also widens its backward and changes second
        # derivatives. prefer32 widens the accumulator's result instead.
        return jt.flag_scope(amp_reg=jt.amp_flags.prefer32)
    amp_reg = jt.flags.amp_reg
    if half_operands:
        # A half preference plus keep_reduce made the explicit float32 cast
        # inside the reduce constructor come back as a half Var, so the
        # contraction accumulated at the half width: at K=256 the error against
        # the bf16-input reference grew to 3.3%, and a CPU autocast training run
        # drifted far beyond torch's bf16 spread. keep_reduce alone still hands
        # back the input dtype (the reduce constructor rounds once at the end)
        # while the cast and the accumulator stay float32.
        amp_reg &= ~(jt.amp_flags.prefer16 | jt.amp_flags.prefer_bfloat16)
    return jt.flag_scope(amp_reg=amp_reg | jt.amp_flags.keep_reduce)


def _both_half(a, b):
    names = (_jittor_dtype_name(a.dtype), _jittor_dtype_name(b.dtype))
    return names[0] in ("float16", "bfloat16") and names[1] in ("float16", "bfloat16")


def _broadcast_batch_dims(a, b):
    """Broadcast the leading batch dims of two tensors with equal ndim>=3 to a
    common shape (torch matmul/bmm semantics), leaving the trailing two (matrix)
    dims untouched. cublasGemmStridedBatchedEx only supports a single batch
    stride per operand, so a batch dim of size 1 broadcast against >1 (e.g.
    Falcon multi-query attention: [b,nh,q,d] @ [b,1,d,k]) must be materialized
    here before dispatch."""
    if a.ndim != b.ndim or a.ndim < 3:
        return a, b
    # Snapshot metadata for this call: each shape read builds a Python value.
    # Equal batch dimensions are already broadcast and need no per-axis work.
    a_shape, b_shape = a.shape, b.shape
    a_batch, b_batch = list(a_shape[:-2]), list(b_shape[:-2])
    if a_batch == b_batch:
        return a, b
    bshape = []
    for an, bn in zip(a_batch, b_batch):
        if an != bn:
            assert an == 1 or bn == 1, f"dimension not match, a.shape:{a.shape}, b.shape:{b.shape}"
        bshape.append(max(an, bn))
    if a_batch != bshape:
        a = a.expand(bshape + list(a_shape[-2:]))
    if b_batch != bshape:
        b = b.expand(bshape + list(b_shape[-2:]))
    return a, b


#: Every accelerated relay a matrix product can be sent to, and what it takes.
#:
#: | relay                     | device | dtypes                                  |
#: | ------------------------- | ------ | --------------------------------------- |
#: | cublas_matmul (2-D)       | CUDA   | both operands the same float or complex |
#: | cublas_batched_matmul     | CUDA   | both operands the same float or complex |
#: | cublas_matmul (2-D)       | ROCm*  | both operands the same float dtype      |
#: | cublas_batched_matmul     | ROCm*  | both operands the same float dtype      |
#: | mkl_matmul (2-D)          | CPU    | both operands float32, both dense       |
#: | mkl_batched_matmul        | CPU    | both operands float32                   |
#: | blas_matmul (2-D)         | CPU    | both the same float32/64 or complex     |
#: | blas_batched_matmul       | CPU    | both the same float32/64 or complex     |
#: | broadcast * mul + reduce  | any    | everything else                         |
#:
#: Complex on CUDA is ``cublasGemmEx`` with ``CUDA_C_32F``/``CUDA_C_64F``: the
#: generic row it replaces ran a complex64 2048-cube product 43x slower than
#: torch's cgemm. ``ROCm*`` is the ``rocm_legacy`` and ``corex_legacy`` rows,
#: which keep float only until complex is verified on that hardware. Complex on
#: CPU is CBLAS ``cgemm``/``zgemm`` -- numpy's bundled OpenBLAS unless
#: ``JT_BUILD_BLAS_LIB_PATH`` names another (``setup_blas`` in
#: ``build/compile_extern.py``); the generic row was 110x slower than torch.
#: The same library's ``sgemm``/``dgemm`` take float64, which oneDNN never
#: did, and float32 behind oneDNN: without cmake oneDNN does not build, and a
#: float32 2048-cube product fell to the generic row at 5.5 s (torch 13 ms).
#:
#: Four call sites used to spell the cuBLAS row four different ways -- see
#: ``_cublas_can_take``.
#:
#: "Same float dtype" is the *relay's* requirement, not the caller's: a pair
#: that differs is resolved to one dtype before the relay is asked again, so it
#: does not drop to the generic row. See ``_mixed_float_compute_dtype``.


def _same_floating_dtype(a, b):
    """Both operands carry the *same* floating-point dtype.

    This replaces ``"float" in str(dtype)``. The substring is true of bfloat16
    and float64 as well as float32 -- which happens to be right, cuBLAS takes
    all three -- but it is a test on how a dtype is *spelled*, so it also made
    the ``"complex" not in str(dtype)`` tests beside it look load-bearing when
    they can never fire: ``is_float()`` is already false for complex64.
    ``is_float()`` is a flag the dtype carries.

    Same dtype, not same width, and that distinction is the reachable one: the
    C++ relays only assert that the two widths agree, float16 and bfloat16 both
    being two bytes, while the kernel is instantiated from ``a``'s dtype alone.
    """
    return a.dtype == b.dtype and a.dtype.is_float()


def _cublas_can_take(a, b):
    """Whether the cuBLAS relays can compute this product. One predicate.

    The 2-D path tested both operands for complex, the batched path tested only
    ``a`` (harmless: it had already required the two dtypes equal), and
    ``bmm_transpose`` tested nothing at all -- so it handed integer and complex
    operands straight to the relay, which asserts on them, while exactly the
    same product written as ``matmul(a, b.transpose(...))`` computed fine on the
    generic path. Same mathematics, two spellings, one of them a crash.
    """
    return select_kernel("matmul", a, b, False, False) is _cublas_matmul


@native_rule("same_float:cublas_matmul")
def _supports_cublas(a, b, trans_a=False, trans_b=False):
    return _same_floating_dtype(a, b) and get_library_ops("cublas") is not None


def _same_gemm_dtype(a, b):
    """Both operands carry one dtype that CUDA's cuBLAS relays take: a float
    dtype, or complex64/complex128. Mixed pairs -- complex64 with float64 is
    as wide as complex64 with complex64 -- are not, and the C++ relays assert
    on them."""
    return a.dtype == b.dtype and (a.dtype.is_float() or a.dtype.is_complex())


_CUBLAS_READY_NOTIFIED = False


def _notify_cublas_ready():
    global _CUBLAS_READY_NOTIFIED
    if _CUBLAS_READY_NOTIFIED:
        return
    _CUBLAS_READY_NOTIFIED = True
    from jittor._runtime import dispatch as _dispatch

    with _dispatch._lock:
        _dispatch._invalidate()


@native_rule("same_float_or_complex:cublas_matmul")
def _supports_cublas_complex(a, b, trans_a=False, trans_b=False):
    if not _same_gemm_dtype(a, b):
        return False
    ops = get_library_ops("cublas")
    if ops is None:
        return False
    _notify_cublas_ready()
    return True


def _cublas_matmul(a, b, trans_a=False, trans_b=False):
    if not trans_a and _jittor_dtype_name(a.dtype) == "float32" and a.placement_backend == 1:
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import tiny_2d_matmul

        specialized = tiny_2d_matmul(a, b, trans_a, trans_b)
        if specialized is not None:
            return specialized
    ops = get_library_ops("cublas")
    _notify_cublas_ready()
    return ops.cublas_matmul(a, b, trans_a, trans_b)


def _cublas_batched_matmul(
    a, b, trans_a=False, trans_b=False, alpha=1.0, *, sequence_major_output=False
):
    if sequence_major_output:
        a, b = _broadcast_batch_dims(a, b)
        ops = get_library_ops("cublas")
        _notify_cublas_ready()
        return ops.cublas_batched_matmul(a, b, trans_a, trans_b, alpha, True)
    if _jittor_dtype_name(a.dtype) == "float32" and a.placement_backend == 1:
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            narrow_batched_matmul,
            short_batched_matmul,
            small_col_batched_matmul,
            tiny_batched_matmul,
        )

        specialized = tiny_batched_matmul(a, b, trans_a, trans_b, alpha)
        if specialized is None and trans_a and not trans_b:
            specialized = small_col_batched_matmul(a, b, trans_a, trans_b, alpha)
        if (
            specialized is None
            and jt.flags.keep_graph == 2
            and jt.flags.no_grad
            and not trans_a
            and alpha == 1.0
        ):
            from ._layout import peel_pending_contiguous_slice_view

            pa = peel_pending_contiguous_slice_view(a)
            pb = peel_pending_contiguous_slice_view(b)
            specialized = short_batched_matmul(pa, pb, trans_b)
            if specialized is None and not trans_b:
                specialized = narrow_batched_matmul(a, b)
        if specialized is not None:
            return specialized
    if type(alpha) is float:
        result = jt.core._cublas_matmul_matching_batch(a, b, trans_a, trans_b, alpha)
        if result is not None:
            return result
    a, b = _broadcast_batch_dims(a, b)
    op = get_library_ops("cublas").cublas_batched_matmul
    if alpha == 1.0:
        return op(a, b, trans_a, trans_b)
    return op(a, b, trans_a, trans_b, alpha)


def _supports_mkl(a, b, trans_a=False, trans_b=False):
    """oneDNN's 2-D relay: float32, and both operands actually dense.

    The generic row this stands in front of is not a fallback in name only --
    measured on this machine, a 1024-cube float32 product runs 3.52 s through
    ``broadcast * mul + reduce`` against 0.036 s for the same product in NumPy,
    99x. The CPU row used to be reached by ``MatmulTuner`` relaying the fused
    ``broadcast * mul + reduce`` subgraph to ``mkl_matmul`` instead, which is
    why no kernel was registered here; that relay has been dead since expand
    became a storage descriptor (``BroadcastToOp`` is ``OpType::other`` now, so
    the tuner's ``is_op(broadcast_to())`` pattern never matches inside a fused
    op). Registering the row makes the CPU reach oneDNN the same way CUDA
    reaches cuBLAS, without depending on a pattern match over the fused graph.

    Rank and density are this predicate's own requirements, not the dtype
    rule's. ``CublasMatmulOp`` takes a rank>2 operand and flattens it, so the
    callers that hand one to ``_matmul_2d_cublas`` -- ``matmul``'s
    ``len_b == 2 and len_a > 2`` branch and ``matmul_transpose``'s reshape
    branch -- are written for that; ``MklMatmulOp::infer_shape`` asserts rank 2
    instead, and the assert aborts rather than declining. Answering no here
    sends those callers down their own reshape path, which arrives back as a
    rank-2 product. Likewise ``MklMatmulOp::jit_run`` hands ``a->mem_ptr`` to
    ``onednn_matmul_execute`` with the shape alone, so a strided view would be
    read as though it were dense and silently give a wrong product.
    """
    ops = get_library_ops("mkl", load=True)
    if ops is None or not hasattr(ops, "mkl_matmul"):
        return False
    if a.dtype != b.dtype or _jittor_dtype_name(a.dtype) != "float32":
        return False
    if len(a.shape) != 2 or len(b.shape) != 2:
        return False
    if not (a._storage_is_contiguous() and b._storage_is_contiguous()):
        return False
    if _amp_retypes_output_to_half():
        # Same trap `MatmulTuner` declines for, and for the same reason: auto
        # mixed precision retypes the *output* to float16 while the operands
        # stay float32, so an op that is float32 through and through cannot
        # stand in. Here it does not surface in the forward -- it surfaces one
        # step later, when `MklMatmulOp::grad` builds its own op out of a
        # cotangent that came back float16 and `mkl_matmul_op.cc` asserts
        # "support float32 only now". The generic path already writes the
        # requested output dtype, so leave it in place.
        return False
    return True


def _mkl_matmul(a, b, trans_a=False, trans_b=False):
    return get_library_ops("mkl").mkl_matmul(a, b, trans_a, trans_b)


def _supports_mkl_batched(a, b, trans_a=False, trans_b=False):
    ops = get_library_ops("mkl", load=True)
    if ops is None or not hasattr(ops, "mkl_batched_matmul"):
        return False
    if a.dtype != b.dtype or _jittor_dtype_name(a.dtype) != "float32":
        return False
    if _amp_retypes_output_to_half():
        # `MklBatchedMatmulOp::grad` builds its own op out of the cotangent the
        # same way the 2-D one does, so it walks into the same assert. The two
        # rows of the table have to decline together or `bmm` and `matmul` on
        # identical operands stop agreeing about which relay they can use.
        return False
    return True


def _mkl_batched_matmul(a, b, trans_a=False, trans_b=False):
    a, b = _broadcast_batch_dims(a, b)
    return get_library_ops("mkl").mkl_batched_matmul(a, b, trans_a, trans_b)


_BLAS_DTYPES = {"float32", "float64", "complex64", "complex128"}


def _same_blas_dtype(a, b):
    """One dtype CBLAS has a GEMM for. A float32 pair is declined when AMP
    would retype the output to a half, for the reason ``_supports_mkl`` gives:
    the relay's backward would rebuild itself from a half cotangent."""
    if a.dtype != b.dtype or _jittor_dtype_name(a.dtype) not in _BLAS_DTYPES:
        return False
    return a.dtype.is_complex() or not _amp_retypes_output_to_half()


@native_rule("same_blas:blas_matmul")
def _supports_blas(a, b, trans_a=False, trans_b=False):
    """CBLAS's 2-D relay: one float32/float64/complex dtype, rank 2.

    Rank is the relay's own requirement, as for oneDNN: ``BlasMatmulOp``
    asserts rank 2, so a rank>2 operand is declined here and its caller takes
    the reshape route back to a rank-2 product.
    """
    if not _same_blas_dtype(a, b) or len(a.shape) != 2 or len(b.shape) != 2:
        return False
    return get_library_ops("blas", load=True) is not None


def _blas_matmul(a, b, trans_a=False, trans_b=False):
    return get_library_ops("blas").blas_matmul(a, b, bool(trans_a), bool(trans_b))


@native_rule("same_blas:blas_batched_matmul")
def _supports_blas_batched(a, b, trans_a=False, trans_b=False):
    if not _same_blas_dtype(a, b):
        return False
    return get_library_ops("blas", load=True) is not None


def _blas_batched_matmul(a, b, trans_a=False, trans_b=False):
    a, b = _broadcast_batch_dims(a, b)
    return get_library_ops("blas").blas_batched_matmul(a, b, trans_a, trans_b)


def _operand(name, x):
    """`a:float32[2, 3]` -- an operand as a shape error names it."""
    return "%s:%s%s" % (name, x.dtype, list(x.shape))


def _check_matmul_shapes(a, b, trans_a=False, trans_b=False, op="matmul", names=("a", "b")):
    """Reject a product the two shapes cannot form, and say which dims disagree.

    This is the operand boundary of every matrix product in the frontend, so it
    is where the C++ standard applies: a caller mistake raises a catchable
    ``jt.JittorShapeError`` -- a ``RuntimeError``, the type torch raises for the
    same mistake and the type ``USER_CHECK`` raises across the border in C++,
    and a ``ValueError``, the type conv raises -- and the message names the
    operation, both operands with their dtype and shape, and *which* dim of
    which operand is wrong.

    It used to be three bare ``assert`` statements. ``AssertionError`` is the
    wrong type twice over: ``python -O`` deletes the check altogether, and it is
    the exception a broken invariant raises, not the one a caller catches. Two
    of the three said only ``dimension not match, a.shape:[3,4,],
    b.shape:[5,6,]`` -- the same sentence for a contracted dim and for a batch
    dim, leaving the reader to work out which of the four numbers was the
    complaint, and which of the several ops that share this helper had raised it.

    Deliberately not a module-level helper: ``tests/nn/test_acl_registry_routing``
    loads the routing functions of this file by name through the AST, so a
    private function called from here would have to be named there too.
    """
    # The message formatter used to be a nested `describe`, i.e. a closure built
    # on every call -- including the successful ones, which are all of them in a
    # model. It is now inlined into the two error paths; the text is unchanged.
    a_ndim = a.ndim
    b_ndim = b.ndim
    a_name, b_name = names
    if a_ndim == 0 or b_ndim == 0:
        raise jt.JittorShapeError(
            "%s: both operands need at least 1 dim, but got %s (%d-D) and %s (%d-D)"
            % (op, _operand(a_name, a), a_ndim, _operand(b_name, b), b_ndim)
        )
    a_axis = 0 if a_ndim == 1 else (-2 if trans_a else -1)
    b_axis = 0 if b_ndim == 1 else (-1 if trans_b else -2)
    a_shape, b_shape = a.shape, b.shape
    inner_a = a_shape[a_axis]
    inner_b = b_shape[b_axis]
    if inner_a != inner_b:
        lhs, rhs = _operand(a_name, a), _operand(b_name, b)
        raise jt.JittorShapeError(
            "%s: shapes cannot be multiplied, %s and %s: dim %d of %s is "
            "%d but dim %d of %s is %d, and the two contracted dims must be equal"
            % (op, lhs, rhs, a_axis, a_name, inner_a, b_axis, b_name, inner_b)
        )
    # `shape[:-2]` is empty as soon as either operand has 2 dims or fewer, so
    # the loop below cannot run then -- but it still built two slices, two
    # reversed views, a zip and an enumerate to discover that, on every matrix
    # product in every model. `nn.Linear` is exactly that shape.
    if a_ndim <= 2 or b_ndim <= 2:
        return
    a_batch, b_batch = a_shape[:-2], b_shape[:-2]
    if a_batch == b_batch:
        return
    for offset, (left, right) in enumerate(zip(reversed(a_batch), reversed(b_batch))):
        if left != right and left != 1 and right != 1:
            lhs, rhs = _operand(a_name, a), _operand(b_name, b)
            raise jt.JittorShapeError(
                "%s: batch dims do not broadcast, %s and %s: dim %d is "
                "%d in %s and %d in %s, which must be equal or 1 in one of them"
                % (op, lhs, rhs, -3 - offset, left, a_name, right, b_name)
            )


def matmul_transpose(a, b, *, _op="matmul_transpose", _names=("a", "b")):
    """
    returns a * b^T

    ``_op`` and ``_names`` name the call and operands in a shape error, for a
    caller that is not itself spelled ``matmul_transpose(a, b)`` -- ``linear``.
    """
    _check_matmul_shapes(a, b, trans_b=True, op=_op, names=_names)
    if b.ndim > 2:
        # Preserve batch axes and let the shared matmul route broadcast them.
        axes = list(range(b.ndim))
        axes[-1], axes[-2] = axes[-2], axes[-1]
        return jt.nn.matmul(a, b.transpose(axes))
    if len(b.shape) != 2:
        raise jt.JittorShapeError(
            "matmul_transpose: b must be 2-D once a is, but got "
            "a:%s%s and b:%s%s" % (a.dtype, list(a.shape), b.dtype, list(b.shape))
        )
    # A batched `a` is flattened and the result un-flattened, but by falling
    # through rather than recursing into this function. A recursive branch for
    # exactly this case used to sit above the `b` rank check, and it undid the
    # optimisation below: every `nn.Linear` on a batched input -- which is
    # every transformer layer -- took it, paid `_check_matmul_shapes` twice and
    # both reshapes, and measured ~12 us more host time per call than the
    # fall-through. The two are equivalent; only this one is cheap.
    restore = None
    if len(a.shape) != 2:
        # The 2-D kernel reads `a` as its flattened `(prod(leading), m)`, which
        # for a dense row-major buffer is the same pointer and the same leading
        # dimension -- so hand it the rank it already has instead of reshaping
        # into rank 2 and back out. Those two reshapes are pure views that
        # generate no code, but a graph node each, and measured 5.8 of the 7.9
        # us this function costs per call. `> 2`, not `!= 2`: a rank-1 `a`
        # reaches here too and its flattening is `(1, m)` -- a row the reshape
        # has to add, not a rank the kernel can read off the buffer. A strided
        # `a` is not described by the flattening and keeps the reshape.
        if len(a.shape) > 2 and a._storage_is_contiguous():
            fast = _matmul_2d_cublas(a, b, 0, 1)
            if fast is not None:
                return fast
        restore = tuple(int(d) for d in a.shape[:-1]) + (int(b.shape[0]),)
        m_rows = 1
        for d in a.shape[:-1]:
            m_rows *= int(d)
        a = a.reshape((m_rows, int(a.shape[-1])))
    fast = _matmul_2d_cublas(a, b, 0, 1)
    if fast is not None:
        return fast if restore is None else fast.reshape(restore)

    out = _matmul_transpose_contraction(a, b)
    return out if restore is None else out.reshape(restore)


def _matmul_transpose_contraction(a, b, fp32_output=False):
    shape = list(a.shape)[:-1] + list(b.shape)
    with _contraction_scope(fp32_output, _both_half(a, b)):
        a = a.broadcast(shape, [len(shape) - 2])
        b = b.broadcast(shape)
        return (a * b).sum(len(shape) - 1)


class _BFloat16MatmulAccumulator(jt.Function):
    """Keep the GEMM gradient's accumulation before its BF16 rounding."""

    def _run_call(self, a, b):
        # The default Function inputs are taped for first derivatives. Keep
        # independent holders of the original graph for higher derivatives;
        # caller assign must not change the values saved by this invocation.
        self.a, self.b = (jt.ops.reshape(value, value.shape) for value in (a, b))
        return super()._run_call(a, b)

    def execute(self, a, b):
        return _matmul_transpose_contraction(a, b, fp32_output=True)

    def grad(self, g):
        g = g.cast(self.a.dtype)
        # A generic elementwise backward rounds each broadcast contribution
        # before reducing it. A GEMM rounds its completed gradient instead.
        # Reuse exactly the same contraction and retain this boundary at every
        # derivative order, as the native GEMM providers do.
        da = _BFloat16MatmulAccumulator.apply(g, self.b.transpose()).cast(self.a.dtype)
        db = _BFloat16MatmulAccumulator.apply(g.transpose(), self.a.transpose()).cast(self.b.dtype)
        return da, db


_CPU_HAS_ONEDNN_BF16 = None


def _cpu_has_onednn_bf16():
    global _CPU_HAS_ONEDNN_BF16
    if _CPU_HAS_ONEDNN_BF16 is None:
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                flags = f.read()
            _CPU_HAS_ONEDNN_BF16 = (
                "avx512_bf16" in flags
                or "amx_bf16" in flags
                or all(tok in flags for tok in ("avx512f", "avx512bw", "avx512vl"))
            )
        except OSError:
            _CPU_HAS_ONEDNN_BF16 = True
    return _CPU_HAS_ONEDNN_BF16


def _bfloat16_matmul_accumulator(a, b):
    """CPU BF16 operands with a FP32 result, before Linear's bias rounding."""
    if 0 in a.shape or 0 in b.shape:
        return _BFloat16MatmulAccumulator.apply(a, b)
    ops = get_library_ops("mkl", load=True)
    if ops is not None and _cpu_has_onednn_bf16():
        return ops.mkl_matmul(a, b, False, True, True)
    # use_mkl=0 or CPUs without AVX512/AMX BF16 use the native opmath route.
    return _BFloat16MatmulAccumulator.apply(a, b)


def bmm_transpose(a, b):
    """
    returns a * b^T
    """
    if a.ndim <= 2 or b.ndim <= 2:
        raise jt.JittorShapeError(
            "bmm_transpose: both operands must have more than 2 dims (a batch "
            "dim and a matrix), but got a:%s%s and b:%s%s"
            % (a.dtype, list(a.shape), b.dtype, list(b.shape))
        )
    _check_matmul_shapes(a, b, trans_b=True, op="bmm_transpose")
    # The same scope as `matmul` and `matmul_transpose`. It is what tells the
    # reduce in the generic path below to hand back the operands' dtype rather
    # than the float32 it accumulates in, so leaving it off here made the same
    # product depend on which of the three names the caller reached for.
    with _contraction_scope(half_operands=_both_half(a, b)):
        kernel = select_kernel("batched_matmul", a, b, 0, 1)
        if kernel is not None:
            return kernel(a, b, 0, 1)
        t = list(range(b.ndim))
        t[-1], t[-2] = t[-2], t[-1]
        return jt.nn.bmm(a, b.transpose(t))


def bmm(a, b):
    """batch matrix multiply,
    shape of input a is [batch, n, m],
    shape of input b is [batch, m, k],
    return shape is [batch, n, k]

    Example::

        import jittor as jt
        from jittor import nn

        batch, n, m, k = 100, 5, 6, 7

        a = jt.random((batch, n, m))
        b = jt.random((batch, m, k))
        c = nn.bmm(a, b)
    """
    if len(a.shape) <= 2 or len(b.shape) <= 2:
        raise jt.JittorShapeError(
            "bmm: both operands must have more than 2 dims (a batch dim and a "
            "matrix), but got a:%s%s and b:%s%s" % (a.dtype, list(a.shape), b.dtype, list(b.shape))
        )
    return jt.nn.matmul(a, b)


def baddbmm(input, batch1, batch2, beta=1, alpha=1):
    res = jt.nn.bmm(batch1, batch2)
    if alpha != 1:
        res = res * alpha
    if beta == 0:
        return res
    return beta * input + res


def _mixed_float_compute_dtype(a, b):
    """Single dtype to compute a *mixed* floating pair in, or ``None``.

    cuBLAS takes both operands in one dtype, and the registered rows are
    selected on the operands' own dtypes (``_same_floating_dtype``), so a pair
    with two different floating dtypes matched no kernel and fell through to a
    caller's fallback. For the two matrix routes that fallback is the
    outer-product form -- ``matmul_transpose`` builds ``a.shape[:-1] +
    b.shape`` and reduces it, which is ``[B, out, in]`` *materialized*.

    That is not a corner case. ``torch.autocast`` hands exactly this pair to
    every ``nn.Linear`` whose weights were pre-cast to float16, which is what
    vLLM-Omni's H3 video VAE does to its decoder blocks: float32 activations
    against float16 weights. The measured cost at 512x2048x6144 was 53.6 ms
    against cuBLAS's 0.5 ms (107x), and at the VAE's real 1797 rows the
    temporary is 86 GiB -- the encode/decode died there with an accelerator
    out-of-memory it could not recover from, and the run that did fit spent
    671 s of its 710 s inside it.

    Which dtype to resolve to:

    * inside an autocast/AMP region, the precision that region asked for --
      an explicit bfloat16 preference, or the legacy float16 preference
      (which keeps bfloat16 operands). This reproduces
      torch: autocast casts a float32 activation to the autocast dtype before
      the product, so a float16 result is what the model expects to get back,
      and the H3 VAE's bit-exact residual kernel requires it;
    * outside one, the pair's promoted type, widest first. Real torch raises
      for a mixed float product, so any single dtype is an improvement on an
      86 GiB temporary.

    Returns ``None`` when the two already share a dtype or either is not
    floating, leaving every existing route exactly as it was.
    """
    if a.dtype == b.dtype:
        return None
    if not (a.dtype.is_float() and b.dtype.is_float()):
        return None
    names = (_jittor_dtype_name(a.dtype), _jittor_dtype_name(b.dtype))
    amp_reg = int(jt.flags.amp_reg)
    if amp_reg & jt.amp_flags.prefer32:
        return "float32"
    if amp_reg & jt.amp_flags.prefer_bfloat16:
        return "bfloat16"
    if amp_reg & jt.amp_flags.prefer16:
        return "bfloat16" if "bfloat16" in names else "float16"
    for wider in ("float64", "float32"):
        if wider in names:
            return wider
    return "float32"  # float16 x bfloat16


def _matmul_2d_cublas(a, b, trans_a=0, trans_b=0):
    return _matmul_kernel_dispatch("matmul", a, b, trans_a, trans_b)


def _matmul_kernel_dispatch(op, a, b, trans_a, trans_b):
    """Run a product on the accelerated relay registered for ``op``.

    cuBLAS on CUDA, oneDNN's batched relay on CPU -- whichever `select_kernel`
    would have chosen, plus a retry with a resolved dtype so that a mixed
    floating pair never reaches a caller's outer-product fallback; see
    :func:`_mixed_float_compute_dtype`. The cast is applied to both operands,
    so the transpose flags, which describe the layout of the operands handed
    in, stay valid for the cast copies.
    """
    kernel = select_kernel(op, a, b, trans_a, trans_b)
    if kernel is not None:
        return kernel(a, b, trans_a, trans_b)
    dtype = _mixed_float_compute_dtype(a, b)
    if dtype is None:
        return None
    a, b = a.cast(dtype), b.cast(dtype)
    kernel = select_kernel(op, a, b, trans_a, trans_b)
    if kernel is None:
        return None
    return kernel(a, b, trans_a, trans_b)


def _transpose_base_last2(x):
    query = getattr(x, "_is_last2_transpose_view", None)
    if query is not None and query():
        base = x._transpose_view_base()
    else:
        pending = getattr(x, "_is_pending_last2_transpose", None)
        if pending is not None and pending():
            base = x._pending_last2_transpose_base()
        else:
            return None
    if x.is_stop_grad() and not base.is_stop_grad():
        base = base.detach()
    return base


class _AdjointOfTransposeView(jt.Function):
    """Use the base's data and differentiate with respect to the view."""

    def __init__(self, adjoint):
        self.adjoint = adjoint

    def execute(self, view):
        return self.adjoint

    def grad(self, g):
        return _conj_last2(g)


def _conj_last2(x, *, _base=None):
    base = _transpose_base_last2(x) if _base is None else _base
    if base is not None:
        adjoint = base.conj() if x.dtype.is_complex() else base
        if jt.flags.no_grad:
            return adjoint
        if x.is_stop_grad():
            return adjoint if adjoint.is_stop_grad() else adjoint.detach()
        # Reconnect the view for higher-order gradients without evaluating it.
        return _AdjointOfTransposeView(adjoint)(x)
    axes = list(range(x.ndim))
    axes[-1], axes[-2] = axes[-2], axes[-1]
    transposed = x.transpose(axes)
    return transposed.conj() if x.dtype.is_complex() else transposed


def _sum_to_shape(x, shape):
    """Sum ``x`` over the leading and size-1 axes it was broadcast along."""
    shape = list(shape)
    lead = x.ndim - len(shape)
    if lead > 0:
        x = x.sum(list(range(lead)))
    axes = [i for i, (have, want) in enumerate(zip(x.shape, shape)) if want == 1 and have != 1]
    if axes:
        x = x.sum(axes, keepdims=True)
    return x


class _ProductOfOperands(jt.Function):
    """Hand the gradient of a GEMM to the operands the caller passed.

    A transposed operand reaches the GEMM as its untransposed base and a
    transpose flag, so the copy the transpose would make never runs. The
    product then depends on the base and not on the transposed Var: a
    gradient taken with respect to that Var -- ``jt.grad(loss, base.T)`` --
    found no path and came back zero, with a missing-gradient warning, while
    the base's own gradient was right.

    The product is built outside, exactly as before, and returned from
    ``execute``. Taping cuts its own graph and connects the caller's operands
    instead; they stay lazy in the forward (a Tapes input is not executed for
    its data), so the transpose copy is still skipped. ``grad`` is the GEMM
    adjoint on the live operands, ``dA = G B^H`` and ``dB = A^H G``, summed
    back over broadcast batch axes, so it differentiates again.
    """

    def __init__(self, a, b, aa, bb, product):
        from jittor.autograd.policy import get_policy

        self.check_saved_values = get_policy().preserve_requires_grad_on_assignment
        self.forward_needs_grad = (bool(a.requires_grad), bool(b.requires_grad))
        # Freeze holder rebinding without adding pending operand readers.
        self.a = a._alias()
        self.b = b._alias()
        # The resolved bases belong to this forward. Keep them separately:
        # same-Var holder aliases do not copy transpose view metadata.
        self.a_base = aa._alias() if aa is not a else None
        self.b_base = bb._alias() if bb is not b else None
        # Base substitution is valid only for the forward-time storage values.
        self.a_version = tuple(a._saved_storage_version())
        self.b_version = tuple(b._saved_storage_version())
        self.a_base_version = tuple(aa._saved_storage_version())
        self.b_base_version = tuple(bb._saved_storage_version())
        # A ready transpose can own a materialized copy. Its base may then
        # change without changing the value saved by this forward. Pending
        # transposes still rely on the resolved base; shared views carry the
        # same token. These are metadata queries, never pending readers.
        self.a_independent_value = bool(a.is_finished) and (
            self.a_version[1] != self.a_base_version[1]
        )
        self.b_independent_value = bool(b.is_finished) and (
            self.b_version[1] != self.b_base_version[1]
        )
        self.product = product

    def execute(self, a, b):
        return self.product

    def grad(self, g):
        a, b = self.a, self.b
        g = g.cast(self.product.dtype)
        a_base, b_base = self.a_base, self.b_base
        a_value_changed = tuple(a._saved_storage_version()) != self.a_version
        b_value_changed = tuple(b._saved_storage_version()) != self.b_version
        a_base_changed = (
            a_base is not None and tuple(a_base._saved_storage_version()) != self.a_base_version
        )
        b_base_changed = (
            b_base is not None and tuple(b_base._saved_storage_version()) != self.b_base_version
        )
        a_invalid = a_value_changed or (a_base_changed and not self.a_independent_value)
        b_invalid = b_value_changed or (b_base_changed and not self.b_independent_value)
        needs_a, needs_b = self.forward_needs_grad if self.check_saved_values else (True, True)
        if self.check_saved_values and ((needs_a and b_invalid) or (needs_b and a_invalid)):
            raise RuntimeError(
                "one of the variables needed for gradient computation has been "
                "modified by an inplace operation"
            )
        # Independent forward values must not reintroduce their writable base
        # into a pending gradient reader, including higher-order derivatives.
        if (
            a_value_changed
            or a_base_changed
            or (self.check_saved_values and self.a_independent_value)
        ):
            a_base = None
        if (
            b_value_changed
            or b_base_changed
            or (self.check_saved_values and self.b_independent_value)
        ):
            b_base = None
        da = db = None
        if needs_a:
            da = _sum_to_shape(matmul(g, _conj_last2(b, _base=b_base)), a.shape).cast(a.dtype)
        if needs_b:
            db = _sum_to_shape(matmul(_conj_last2(a, _base=a_base), g), b.shape).cast(b.dtype)
        return da, db


class _MatmulSavedVersionGuard(jt.Function):
    """Validate generic transpose products without changing their adjoint."""

    def __init__(self, a, b):
        needs_a, needs_b = bool(a.requires_grad), bool(b.requires_grad)
        self.saved = []
        for operand, needed in ((a, needs_b), (b, needs_a)):
            if needed:
                self.saved.append(operand._alias())
                # The generic product reads this operand, not its transpose
                # base. A materialized transpose can own independent storage.
        self.versions = [tuple(value._saved_storage_version()) for value in self.saved]

    def execute(self, product):
        return product

    def grad(self, gradient):
        if any(
            tuple(value._saved_storage_version()) != version
            for value, version in zip(self.saved, self.versions)
        ):
            raise RuntimeError(
                "one of the variables needed for gradient computation has been "
                "modified by an inplace operation"
            )
        return gradient


_WRAP_MAPPED_MATMUL_OPERAND_GRADS = getattr(jt.core, "_wrap_mapped_matmul_operand_grads", None)


def _keep_operand_grads(a, b, aa, bb, product):
    """``product`` (a GEMM of ``aa``/``bb``) with its gradient routed to
    ``a``/``b`` when an operand was replaced by its transpose base."""
    if product is None or (aa is a and bb is b) or jt.flags.no_grad:
        return product
    from jittor.autograd.policy import get_policy

    check_saved_values = get_policy().preserve_requires_grad_on_assignment
    if (a.is_stop_grad() and b.is_stop_grad()) or (
        not check_saved_values and (aa is a or a.is_stop_grad()) and (bb is b or b.is_stop_grad())
    ):
        return product
    # The mapped callback saves the substituted bases. The assignment policy
    # also needs the original operands and must distinguish independent copies.
    if not check_saved_values and _WRAP_MAPPED_MATMUL_OPERAND_GRADS is not None:
        wrapped = _WRAP_MAPPED_MATMUL_OPERAND_GRADS(product, a, b, aa, bb)
        if wrapped is not None:
            return wrapped
    wrapped = _ProductOfOperands(a, b, aa, bb, product)(a, b)
    if (
        wrapped.placement_backend == 1
        and wrapped.ndim == 3
        and _jittor_dtype_name(product.dtype) == "float32"
    ):
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _PENDING_BMM_NN,
            _PENDING_BMM_NT,
            record_wrapped_pending_bmm,
        )

        if _PENDING_BMM_NT or _PENDING_BMM_NN:
            record_wrapped_pending_bmm(wrapped, product, a, b)
    return wrapped


def _mkl_batched_matmul_is_available(a, b):
    """The CPU row of the table above: oneDNN's batched relay is float32-only.

    float64 and float16 keep the generic path; the complex dtypes have their
    own CBLAS row (``_blas_batched_matmul``).
    """
    return select_kernel("batched_matmul", a, b, False, False) is _mkl_batched_matmul


def matmul(a, b):
    """matrix multiply,

    Example::

        a = jt.random([3])
        b = jt.random([3])
        c = jt.matmul(a, b)
        assert c.shape == [1]

        a = jt.random([3, 4])
        b = jt.random([4])
        c = jt.matmul(a, b)
        assert c.shape == [3]

        a = jt.random([10, 3, 4])
        b = jt.random([4])
        c = jt.matmul(a, b)
        assert c.shape == [10, 3]

        a = jt.random([10, 3, 4])
        b = jt.random([4, 5])
        c = jt.matmul(a, b)
        assert c.shape == [10, 3, 5]

        a = jt.random([10, 3, 4])
        b = jt.random([10, 4, 5])
        c = jt.matmul(a, b)
        assert c.shape == [10, 3, 5]

        a = jt.random([8, 1, 3, 4])
        b = jt.random([10, 4, 5])
        c = jt.matmul(a, b)
        assert c.shape == [8, 10, 3, 5]
    """
    return jt.core._matmul_contraction_call(_matmul_impl, _matmul_fallback, a, b)


def _matmul_fallback(a, b):
    _check_matmul_shapes(a, b)
    if not isinstance(a, jt.Var):
        # The legacy real/imag pair has its own product. Native BLAS kernels
        # accept Vars and must not interpret the pair as a native complex Var.
        from jittor.nn.legacy_complex import ComplexNumber

        if isinstance(a, ComplexNumber) and isinstance(b, ComplexNumber):
            return a @ b
    with _contraction_scope(half_operands=_both_half(a, b)):
        return _matmul_impl(a, b)


_BASE_SELECT_KERNEL = select_kernel


def _frontend_batched_matmul(a, b, tensor_type):
    # Let the normal dispatcher choose the capture-time CUDA schedule.
    if jt.flags.keep_graph == 2:
        return None
    if (
        a.ndim == 2
        and b.ndim == 2
        and a.placement_backend == 1
        and b.placement_backend == 1
        and int(a.shape[0]) >= 64
        and int(a.shape[1]) >= 128
        and int(b.shape[1]) >= 128
        and (getattr(b, "_jt_batched_slice", None) is not None or b._producer_op() == "getitem")
    ):
        return None
    if (
        select_kernel is _BASE_SELECT_KERNEL
        and _matrix_dispatch.select_kernel is _BASE_SELECT_KERNEL
        and _matrix_dispatch.dispatch_context is _matrix_dispatch._NATIVE_DISPATCH_CONTEXT
        and _matrix_dispatch._NATIVE_SELECT is jt.core._kernel_select
    ):
        return jt.core._cublas_matmul_frontend(a, b, tensor_type, _cublas_batched_matmul)
    return None


matmul._frontend_batched_matmul = _frontend_batched_matmul


# --------------------------------------------------------------------------
# Automatic strided-batched grouping for repeated axis-0 slice 2D matmuls
# --------------------------------------------------------------------------

_SLICE_MM_DTYPES = frozenset(("bfloat16", "float16", "float32"))
_SLICE_MM_OBS = {}  # parent_sig -> (a_id, seen_mask, E)
_SLICE_MM_SHARED_A = set()  # confirmed parent_sigs where all E slices share `a`
_SLICE_MM_CACHE = {}  # (kind, a_id, a_ver, b_id, b_ver, trans_b) -> tuple(slices)
_SLICE_MM_CACHE_MAX = 8


class _SharedAStridedBatchedMatmul(jt.Function):
    """Differentiable `out[e] = a @ op(b[e])` with shared 2D `a` [M, K] and 3D `b` [E, ...]."""

    def __init__(self, trans_b=False):
        super().__init__()
        self.trans_b = bool(trans_b)

    def execute(self, a, b):
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _strided_batched_gemm_cuda,
        )

        self.a = a
        self.b = b
        self.batch = int(b.shape[0])
        self.m = int(a.shape[0])
        self.k = int(a.shape[1])
        self.n = int(b.shape[1]) if self.trans_b else int(b.shape[2])
        self.wants_da = not a.is_stop_grad()
        self.wants_db = not b.is_stop_grad()
        return _strided_batched_gemm_cuda(
            a,
            b,
            self.batch,
            self.m,
            self.n,
            self.k,
            False,
            self.trans_b,
            0,
            self.k * self.n,
            self.m * self.n,
            (self.batch, self.m, self.n),
        )

    def grad(self, grad_out):
        if grad_out is None:
            return None, None
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _strided_batched_gemm_cuda,
        )

        a, b = self.a, self.b
        if grad_out.dtype != a.dtype:
            grad_out = grad_out.cast(a.dtype)
        if not grad_out._storage_is_contiguous():
            grad_out = grad_out.contiguous()
        E, M, N, K = self.batch, self.m, self.n, self.k
        da = None
        if self.wants_da:
            da_each = _strided_batched_gemm_cuda(
                grad_out,
                b,
                E,
                M,
                K,
                N,
                False,
                not self.trans_b,
                M * N,
                K * N,
                M * K,
                (E, M, K),
            )
            da = da_each.sum(0)
        db = None
        if self.wants_db:
            if self.trans_b:
                db = _strided_batched_gemm_cuda(
                    grad_out,
                    a,
                    E,
                    N,
                    K,
                    M,
                    True,
                    False,
                    M * N,
                    0,
                    N * K,
                    (E, N, K),
                )
            else:
                db = _strided_batched_gemm_cuda(
                    a,
                    grad_out,
                    E,
                    K,
                    N,
                    M,
                    True,
                    False,
                    0,
                    M * N,
                    K * N,
                    (E, K, N),
                )
        return da, db


class _PairedStridedBatchedMatmul(jt.Function):
    """Differentiable `out[e] = a[e] @ op(b[e])` for contiguous 3D `a` [E, M, K] and `b` [E, ...]."""

    def __init__(self, trans_b=False):
        super().__init__()
        self.trans_b = bool(trans_b)

    def execute(self, a, b):
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _strided_batched_gemm_cuda,
        )

        self.a = a
        self.b = b
        self.batch = int(a.shape[0])
        self.m = int(a.shape[1])
        self.k = int(a.shape[2])
        self.n = int(b.shape[1]) if self.trans_b else int(b.shape[2])
        self.wants_da = not a.is_stop_grad()
        self.wants_db = not b.is_stop_grad()
        return _strided_batched_gemm_cuda(
            a,
            b,
            self.batch,
            self.m,
            self.n,
            self.k,
            False,
            self.trans_b,
            self.m * self.k,
            self.k * self.n,
            self.m * self.n,
            (self.batch, self.m, self.n),
        )

    def grad(self, grad_out):
        if grad_out is None:
            return None, None
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _strided_batched_gemm_cuda,
        )

        a, b = self.a, self.b
        if grad_out.dtype != a.dtype:
            grad_out = grad_out.cast(a.dtype)
        if not grad_out._storage_is_contiguous():
            grad_out = grad_out.contiguous()
        E, M, N, K = self.batch, self.m, self.n, self.k
        da = None
        if self.wants_da:
            da = _strided_batched_gemm_cuda(
                grad_out,
                b,
                E,
                M,
                K,
                N,
                False,
                not self.trans_b,
                M * N,
                K * N,
                M * K,
                (E, M, K),
            )
        db = None
        if self.wants_db:
            if self.trans_b:
                db = _strided_batched_gemm_cuda(
                    grad_out,
                    a,
                    E,
                    N,
                    K,
                    M,
                    True,
                    False,
                    M * N,
                    M * K,
                    N * K,
                    (E, N, K),
                )
            else:
                db = _strided_batched_gemm_cuda(
                    a,
                    grad_out,
                    E,
                    K,
                    N,
                    M,
                    True,
                    False,
                    M * K,
                    M * N,
                    K * N,
                    (E, K, N),
                )
        return da, db


class _BatchedSwiGLUFFNOutput(jt.Function):
    """Differentiable batched SwiGLU-FFN `O[e] = (silu(flat @ Wg[e]) * (flat @ Wu[e])) @ Wd[e]`."""

    def __init__(self, g_det, u_det, h_det):
        super().__init__()
        self.g_det = g_det
        self.u_det = u_det
        self.h_det = h_det

    def execute(self, flat, w_gate, w_up, w_down):
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _strided_batched_gemm_cuda,
        )

        self.flat = flat
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down
        self.E = int(w_down.shape[0])
        self.M = int(flat.shape[0])
        self.D = int(flat.shape[1])
        self.H_dim = int(w_down.shape[1])
        self.O_dim = int(w_down.shape[2])
        self.wants_dflat = not flat.is_stop_grad()
        self.wants_dwg = not w_gate.is_stop_grad()
        self.wants_dwu = not w_up.is_stop_grad()
        self.wants_dwd = not w_down.is_stop_grad()
        return _strided_batched_gemm_cuda(
            self.h_det,
            w_down,
            self.E,
            self.M,
            self.O_dim,
            self.H_dim,
            False,
            False,
            self.M * self.H_dim,
            self.H_dim * self.O_dim,
            self.M * self.O_dim,
            (self.E, self.M, self.O_dim),
        )

    def grad(self, grad_out):
        if grad_out is None:
            return None, None, None, None
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _ROW_SPARSE_PACKED,
            _indexed_dw_bf16_cuda,
            _packed_dh_bf16_cuda,
            _packed_swiglu_bwd_bf16_cuda,
            _scatter_add_active_pair_bf16_cuda,
            _strided_batched_gemm_cuda,
        )

        E, M, D, H_dim, O_dim = self.E, self.M, self.D, self.H_dim, self.O_dim
        rs = _ROW_SPARSE_PACKED.pop(
            (grad_out.var_ptr, tuple(grad_out._saved_storage_version())), None
        )
        if (
            rs is not None
            and _jittor_dtype_name(grad_out.dtype) == "bfloat16"
            and (D % 64) == 0
            and (H_dim % 64) == 0
            and (O_dim % 64) == 0
        ):
            active_rows, active_count = rs
            dwd = (
                _indexed_dw_bf16_cuda(
                    self.h_det,
                    grad_out,
                    active_rows,
                    active_count,
                    False,
                    E,
                    M,
                    H_dim,
                    O_dim,
                )
                if self.wants_dwd
                else None
            )
            need_up = self.wants_dwg or self.wants_dwu or self.wants_dflat
            if not need_up:
                return None, None, None, dwd
            dh_packed = _packed_dh_bf16_cuda(
                grad_out, self.w_down, active_count, E, M, H_dim, O_dim
            )
            dg_packed, du_packed = _packed_swiglu_bwd_bf16_cuda(
                dh_packed,
                self.g_det,
                self.u_det,
                active_rows,
                active_count,
                E,
                M,
                H_dim,
            )
            dwg = (
                _indexed_dw_bf16_cuda(
                    self.flat,
                    dg_packed,
                    active_rows,
                    active_count,
                    True,
                    E,
                    M,
                    D,
                    H_dim,
                )
                if self.wants_dwg
                else None
            )
            dwu = (
                _indexed_dw_bf16_cuda(
                    self.flat,
                    du_packed,
                    active_rows,
                    active_count,
                    True,
                    E,
                    M,
                    D,
                    H_dim,
                )
                if self.wants_dwu
                else None
            )
            dflat = None
            if self.wants_dflat:
                df_g = _packed_dh_bf16_cuda(dg_packed, self.w_gate, active_count, E, M, D, H_dim)
                df_u = _packed_dh_bf16_cuda(du_packed, self.w_up, active_count, E, M, D, H_dim)
                dflat = _scatter_add_active_pair_bf16_cuda(
                    df_g, df_u, active_rows, active_count, E, M, D
                )
            return dflat, dwg, dwu, dwd

        if grad_out.dtype != self.flat.dtype:
            grad_out = grad_out.cast(self.flat.dtype)
        if not grad_out._storage_is_contiguous():
            grad_out = grad_out.contiguous()
        dwd = (
            _strided_batched_gemm_cuda(
                self.h_det,
                grad_out,
                E,
                H_dim,
                O_dim,
                M,
                True,
                False,
                M * H_dim,
                M * O_dim,
                H_dim * O_dim,
                (E, H_dim, O_dim),
            )
            if self.wants_dwd
            else None
        )
        need_up = self.wants_dwg or self.wants_dwu or self.wants_dflat
        if not need_up:
            return None, None, None, dwd
        dh = _strided_batched_gemm_cuda(
            grad_out,
            self.w_down,
            E,
            M,
            H_dim,
            O_dim,
            False,
            True,
            M * O_dim,
            H_dim * O_dim,
            M * H_dim,
            (E, M, H_dim),
        )
        from jittor.backends.cuda.kernels.nn.silu_cuda import _swiglu_backward_cuda

        dg, du = _swiglu_backward_cuda(dh, self.g_det, self.u_det)
        dwg = (
            _strided_batched_gemm_cuda(
                self.flat,
                dg,
                E,
                D,
                H_dim,
                M,
                True,
                False,
                0,
                M * H_dim,
                D * H_dim,
                (E, D, H_dim),
            )
            if self.wants_dwg
            else None
        )
        dwu = (
            _strided_batched_gemm_cuda(
                self.flat,
                du,
                E,
                D,
                H_dim,
                M,
                True,
                False,
                0,
                M * H_dim,
                D * H_dim,
                (E, D, H_dim),
            )
            if self.wants_dwu
            else None
        )
        dflat = None
        if self.wants_dflat:
            df_g = _strided_batched_gemm_cuda(
                dg,
                self.w_gate,
                E,
                M,
                D,
                H_dim,
                False,
                True,
                M * H_dim,
                D * H_dim,
                M * D,
                (E, M, D),
            )
            df_u = _strided_batched_gemm_cuda(
                du,
                self.w_up,
                E,
                M,
                D,
                H_dim,
                False,
                True,
                M * H_dim,
                D * H_dim,
                M * D,
                (E, M, D),
            )
            dflat = (df_g + df_u).sum(0)
        return dflat, dwg, dwu, dwd


class _UnbindAxis0(jt.Function):
    """Zero-copy axis-0 unbind with a single-kernel fused stack backward."""

    def __init__(self, allow_row_sparse=False):
        super().__init__()
        self.allow_row_sparse = bool(allow_row_sparse)

    def execute(self, x):
        self.full_shape = tuple(int(d) for d in x.shape)
        self.dtype = _jittor_dtype_name(x.dtype)
        return tuple(x[i] for i in range(self.full_shape[0]))

    def grad(self, *grads):
        if all(g is None for g in grads):
            return None
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _stack_grads_axis0_cuda,
        )

        return _stack_grads_axis0_cuda(
            grads, self.full_shape, self.dtype, allow_row_sparse=self.allow_row_sparse
        )


def unbind_axis0_batched(x, allow_row_sparse=False):
    """Return tuple of axis-0 views of `x` [E, M, N], tagged for batched chaining."""
    E = int(x.shape[0])
    if jt.flags.no_grad or x.is_stop_grad():
        slices = tuple(x[i] for i in range(E))
    else:
        slices = _UnbindAxis0(allow_row_sparse=allow_row_sparse)(x)
    ver = x._saved_storage_version()
    for i, s in enumerate(slices):
        s._jt_batched_slice = (x, i, E, ver)
    return slices


def batched_swiglu_ffn_output(flat, w_gate, w_up, w_down, g_act, u_act, h_act):
    return _BatchedSwiGLUFFNOutput(g_act.detach(), u_act.detach(), h_act.detach())(
        flat, w_gate, w_up, w_down
    )


def shared_a_batched_slice_matmul(a, b, trans_b=False):
    if jt.flags.no_grad or (a.is_stop_grad() and b.is_stop_grad()):
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _strided_batched_gemm_cuda,
        )

        E = int(b.shape[0])
        M, K = int(a.shape[0]), int(a.shape[1])
        N = int(b.shape[1]) if trans_b else int(b.shape[2])
        return _strided_batched_gemm_cuda(
            a, b, E, M, N, K, False, trans_b, 0, K * N, M * N, (E, M, N)
        ).stop_grad()
    return _SharedAStridedBatchedMatmul(trans_b=trans_b)(a, b)


def paired_batched_slice_matmul(a, b, trans_b=False):
    if jt.flags.no_grad or (a.is_stop_grad() and b.is_stop_grad()):
        from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
            _strided_batched_gemm_cuda,
        )

        E, M, K = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
        N = int(b.shape[1]) if trans_b else int(b.shape[2])
        return _strided_batched_gemm_cuda(
            a, b, E, M, N, K, False, trans_b, M * K, K * N, M * N, (E, M, N)
        ).stop_grad()
    return _PairedStridedBatchedMatmul(trans_b=trans_b)(a, b)


def _parent_slice_sig(parent, dtype):
    raw_addr = parent._storage_address
    addr = int(raw_addr() if callable(raw_addr) else raw_addr)
    shape = tuple(int(d) for d in parent.shape)
    return (addr if addr else int(parent.var_ptr), shape, dtype)


def _extract_axis0_slice(v):
    """If `v` is a contiguous 2D slice `parent[idx]` along axis 0 of a 3D contiguous tensor,
    return `(parent, idx, E, is_batched_tag)`."""
    tag = getattr(v, "_jt_batched_slice", None)
    if tag is not None:
        parent, idx, E, ver = tag
        if parent._saved_storage_version() == ver:
            return parent, idx, E, True
    if not v._storage_is_contiguous() or v._producer_op() != "getitem":
        return None
    inputs = v._inputs()
    if len(inputs) != 1:
        return None
    parent = inputs[0]
    if parent.ndim != 3 or not parent._storage_is_contiguous() or parent.dtype != v.dtype:
        return None
    E = int(parent.shape[0])
    if not (2 <= E <= 64):
        return None
    if int(parent.shape[1]) != int(v.shape[0]) or int(parent.shape[2]) != int(v.shape[1]):
        return None
    slice_elems = int(v.shape[0]) * int(v.shape[1])
    if slice_elems <= 0:
        return None
    off = int(v._storage_offset()) - int(parent._storage_offset())
    if off < 0 or (off % slice_elems) != 0:
        return None
    idx = off // slice_elems
    if not (0 <= idx < E):
        return None
    return parent, idx, E, False


def _cache_batched_slices(key, slices, count):
    if len(_SLICE_MM_CACHE) >= _SLICE_MM_CACHE_MAX:
        _SLICE_MM_CACHE.pop(next(iter(_SLICE_MM_CACHE)))
    entry = [slices, (1 << count) - 1]
    _SLICE_MM_CACHE[key] = entry
    return entry


def _consume_batched_slice(key, entry, idx):
    out = entry[0][idx]
    entry[1] &= ~(1 << idx)
    if entry[1] == 0:
        _SLICE_MM_CACHE.pop(key, None)
    return out


def _choose_slice_chunk_size(E, M, N, dtype):
    """Choose the batch grouping size for stacked axis-0 slice matmuls.

    Grouping all E slices (up to 16) avoids per-chunk setitem gradient copies
    into the 3D weight parameter and saturates all SMs in a single strided
    batched GEMM.
    """
    if E <= 16:
        return E
    for c in (16, 8, 4, 2):
        if (E % c) == 0:
            return c
    return E


def _try_batched_slice_matmul(a, b, trans_b=False):
    if (
        (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)
        or a.placement_backend != 1
        or b.placement_backend != 1
        or (a.device_id >= 0 and b.device_id >= 0 and a.device_id != b.device_id)
    ):
        return None
    dtype = _jittor_dtype_name(a.dtype)
    if dtype not in _SLICE_MM_DTYPES or _jittor_dtype_name(b.dtype) != dtype:
        return None
    if not a._storage_is_contiguous() or not b._storage_is_contiguous():
        return None
    M, K = int(a.shape[0]), int(a.shape[1])
    N = int(b.shape[0]) if trans_b else int(b.shape[1])
    if M < 64 or K < 128 or N < 128:
        return None
    b_info = _extract_axis0_slice(b)
    if b_info is None:
        return None
    W, idx_b, E, _ = b_info
    if get_library_ops("cublas") is None:
        return None

    # Case 1: Paired batched input `H[local_i] @ op(W[start + local_i])` where `H` is already batched.
    a_info = _extract_axis0_slice(a)
    if a_info is not None and a_info[3]:
        H, local_a, C = a_info[0], a_info[1], a_info[2]
        if (idx_b % C) == local_a and (idx_b - local_a) + C <= E:
            start = idx_b - local_a
            ckey = (
                "paired",
                H.id,
                tuple(H._saved_storage_version()),
                W.id,
                tuple(W._saved_storage_version()),
                start,
                C,
                trans_b,
                jt.flags.no_grad,
            )
            entry = _SLICE_MM_CACHE.get(ckey)
            if entry is None:
                from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
                    _sm80_bf16_mma_supported,
                )

                W_chunk = W if (start == 0 and C == E) else W[start : start + C]
                sw_orig = getattr(H, "_jt_batched_swiglu_origin", None)
                use_fused_ffn = (
                    sw_orig is not None
                    and not jt.flags.no_grad
                    and not trans_b
                    and dtype == "bfloat16"
                    and 2 <= C <= 16
                    and M >= 64
                    and (K % 64) == 0
                    and (N % 64) == 0
                    and (int(sw_orig[0].shape[1]) % 64) == 0
                    and H._saved_storage_version() == sw_orig[5]
                    and sw_orig[0]._saved_storage_version() == sw_orig[6]
                    and sw_orig[1]._saved_storage_version() == sw_orig[7]
                    and sw_orig[2]._saved_storage_version() == sw_orig[8]
                    and _sm80_bf16_mma_supported()
                )
                if use_fused_ffn:
                    flat_src, wg_chunk, wu_chunk, G_act, U_act = sw_orig[:5]
                    Y = batched_swiglu_ffn_output(
                        flat_src, wg_chunk, wu_chunk, W_chunk, G_act, U_act, H
                    )
                    slices = unbind_axis0_batched(Y, allow_row_sparse=True)
                else:
                    Y = paired_batched_slice_matmul(H, W_chunk, trans_b=trans_b)
                    slices = unbind_axis0_batched(Y)
                entry = _cache_batched_slices(ckey, slices, C)
            return _consume_batched_slice(ckey, entry, local_a)

    # Case 2: Shared 2D input `a @ op(W[e])` over all E slices of `W`.
    sig = _parent_slice_sig(W, dtype)
    if sig in _SLICE_MM_SHARED_A:
        C = _choose_slice_chunk_size(E, M, N, dtype)
        if C < 2:
            return None
        start = (idx_b // C) * C
        local_idx = idx_b - start
        ckey = (
            "shared_a",
            a.id,
            tuple(a._saved_storage_version()),
            W.id,
            tuple(W._saved_storage_version()),
            start,
            C,
            trans_b,
            jt.flags.no_grad,
        )
        entry = _SLICE_MM_CACHE.get(ckey)
        if entry is None:
            W_chunk = W if (start == 0 and C == E) else W[start : start + C]
            Y = shared_a_batched_slice_matmul(a, W_chunk, trans_b=trans_b)
            Y._jt_shared_a_origin = (
                a,
                W_chunk,
                trans_b,
                Y._saved_storage_version(),
                a._saved_storage_version(),
            )
            slices = unbind_axis0_batched(Y)
            entry = _cache_batched_slices(ckey, slices, C)
        return _consume_batched_slice(ckey, entry, local_idx)

    # Observe slice access pattern across `e = 0..E-1` for the same `a`.
    obs = _SLICE_MM_OBS.get(sig)
    if obs is None or obs[0] != a.id:
        mask = 1 << idx_b
        _SLICE_MM_OBS[sig] = (a.id, mask, E)
        if len(_SLICE_MM_OBS) > 256:
            _SLICE_MM_OBS.pop(next(iter(_SLICE_MM_OBS)))
    else:
        mask = obs[1] | (1 << idx_b)
        if mask == ((1 << E) - 1):
            _SLICE_MM_SHARED_A.add(sig)
            _SLICE_MM_OBS.pop(sig, None)
            if len(_SLICE_MM_SHARED_A) > 256:
                _SLICE_MM_SHARED_A.pop()
        else:
            _SLICE_MM_OBS[sig] = (a.id, mask, E)
    return None


def _matmul_impl(a, b):
    len_a = a.ndim
    len_b = b.ndim
    if len_b == 1:
        # a: [n, m], b:[m], c:[n]
        return (a * b).sum(-1)
    if len_a == 1:
        # a: [n], b: [..., n, k], c: [..., k]
        return (a.broadcast(b, [-1]) * b).sum(-2)
    if len_a == 2 and len_b == 2:
        # a: [n, m], b: [m, k], c: [n, k]
        a_base = _transpose_base_last2(a)
        b_base = _transpose_base_last2(b)
        if a_base is None:
            batched = _try_batched_slice_matmul(
                a, b_base if b_base is not None else b, trans_b=(b_base is not None)
            )
            if batched is not None:
                return batched
        aa = a_base if a_base is not None else a
        bb = b_base if b_base is not None else b
        fast = _matmul_2d_cublas(
            aa,
            bb,
            1 if a_base is not None else 0,
            1 if b_base is not None else 0,
        )
        if fast is not None:
            return _keep_operand_grads(a, b, aa, bb, fast)
    if len_a >= 3 and len_a == len_b:
        # bmm
        # a: [..., n, m], b: [..., m, k], c:[..., n, k]
        if (
            len_a in (3, 4)
            and jt.flags.no_grad
            and a.placement_backend == 1
            and _jittor_dtype_name(a.dtype) in ("float32", "float16", "bfloat16")
        ):
            from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
                try_fused_attention_matmul,
            )

            fused_attn = try_fused_attention_matmul(a, b)
            if fused_attn is not None:
                return fused_attn
        if (
            len_a == 3
            and jt.flags.no_grad
            and not (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)
            and a.placement_backend == 1
            and b.placement_backend == 1
            and _jittor_dtype_name(a.dtype) == "float32"
            and _jittor_dtype_name(b.dtype) == "float32"
        ):
            from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
                try_scaled_or_tuned_bmm_cuda,
            )

            scaled_bmm = try_scaled_or_tuned_bmm_cuda(a, b)
            if scaled_bmm is not None:
                return scaled_bmm
        a_base = _transpose_base_last2(a)
        b_base = _transpose_base_last2(b)
        aa = a_base if a_base is not None else a
        bb = b_base if b_base is not None else b
        trans_a, trans_b = a_base is not None, b_base is not None
        fast = _matmul_kernel_dispatch("batched_matmul", aa, bb, trans_a, trans_b)
        if fast is not None:
            if (
                len_a in (3, 4)
                and jt.flags.no_grad
                and fast.placement_backend == 1
                and _jittor_dtype_name(fast.dtype) in ("float32", "float16", "bfloat16")
            ):
                from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
                    record_matmul,
                )

                record_matmul(fast, a, b)
            return _keep_operand_grads(a, b, aa, bb, fast)
    shape = []
    len_c = max(len_a, len_b)
    (n, m), (m_, k) = a.shape[-2:], b.shape[-2:]
    assert m == m_, f"dimension not match, a.shape:{a.shape}, b.shape:{b.shape}"
    # a: [..., n, m]
    # b: [..., m, k]
    # cc:[..., n, m, k]
    #     -->
    #     012
    if len_b == 2 and len_a > 2:
        # The 2-D kernel reads `a` as its flattened `(prod(leading), m)`,
        # which for a dense row-major buffer is the same pointer and the
        # same leading dimension -- so hand it the higher rank directly
        # rather than reshaping into rank 2 and back out. Those two reshapes
        # are pure views that generate no code, but a graph node each:
        # measured at 64 of the 408 nodes a transformer decode step builds,
        # and 34% of a stack of Linears. `a` must actually be dense for the
        # flattening to describe it, so a strided view keeps the old route.
        if a._storage_is_contiguous():
            b_base = _transpose_base_last2(b)
            bb = b_base if b_base is not None else b
            fast = _matmul_2d_cublas(a, bb, 0, 1 if b_base is not None else 0)
            if fast is not None:
                return _keep_operand_grads(a, b, a, bb, fast)
        # An empty contraction has a known row count even though reshape
        # cannot infer it by dividing the element count by the inner size.
        rows = prod(a.shape[:-1]) if m == 0 else -1
        aa = a.reshape((rows, m))
        cc = jt.nn.matmul(aa, b)
        # print(a.shape, b.shape, cc.shape)
        return cc.reshape(a.shape[:-1] + [k])
    for i in range(len_c - 2):
        ai = len_a - (len_c - i)
        bi = len_b - (len_c - i)
        an = a.shape[ai] if ai >= 0 else 1
        bn = b.shape[bi] if bi >= 0 else 1
        if an != 1 and bn != 1:
            assert an == bn, f"dimension not match, a.shape:{a.shape}, b.shape:{b.shape}"
        cn = max(an, bn)
        shape.append(cn)
    shape.extend([n, m, k])
    guard = None
    if not jt.flags.no_grad and (
        _transpose_base_last2(a) is not None or _transpose_base_last2(b) is not None
    ):
        from jittor.autograd.policy import get_policy

        if get_policy().preserve_requires_grad_on_assignment:
            guard = _MatmulSavedVersionGuard(a, b)
    a = a.broadcast(shape, [-1])
    b = b.broadcast(shape, [-3])
    product = (a * b).sum(-2)
    return guard(product) if guard is not None and guard.saved else product


def bilinear(in1, in2, weight, bias):
    if in1.ndim < 1 or in2.ndim < 1 or tuple(in1.shape[:-1]) != tuple(in2.shape[:-1]):
        raise jt.JittorShapeError(
            f"bilinear(): input1 shape {list(in1.shape)} and input2 shape {list(in2.shape)} must share leading batch dimensions"
        )
    if weight.shape[1] != in1.shape[-1]:
        raise jt.JittorShapeError(
            f"bilinear(): input1 size does not match weight size: got {in1.shape[-1]} but expected {weight.shape[1]}"
        )
    if weight.shape[2] != in2.shape[-1]:
        raise jt.JittorShapeError(
            f"bilinear(): input2 size does not match weight size: got {in2.shape[-1]} but expected {weight.shape[2]}"
        )
    w = weight.transpose((1, 0, 2))
    w = w.reshape((w.shape[0], -1))
    x = jt.nn.matmul(in1, w)
    x = x.reshape(list(x.shape[:-1]) + [weight.shape[0], weight.shape[2]])
    y = in2.unsqueeze(-2)
    z = (x * y).sum(-1)
    if bias is not None:
        z = z + bias
    return z


_FLOAT_DTYPES = {"float16", "bfloat16", "float32", "float64"}
_COMPLEX_DTYPES = {"complex64", "complex128"}
for _backend in ("cuda", "rocm_legacy", "corex_legacy"):
    _complex = _backend == "cuda"
    _dtypes = _FLOAT_DTYPES | _COMPLEX_DTYPES if _complex else _FLOAT_DTYPES
    _supports = _supports_cublas_complex if _complex else _supports_cublas
    register_kernel("matmul", _backend, _cublas_matmul, dtypes=_dtypes, supports=_supports)
    register_kernel(
        "batched_matmul",
        _backend,
        _cublas_batched_matmul,
        dtypes=_dtypes,
        supports=_supports,
    )
register_kernel("matmul", "cpu", _mkl_matmul, dtypes={"float32"}, supports=_supports_mkl)
register_kernel(
    "batched_matmul",
    "cpu",
    _mkl_batched_matmul,
    dtypes={"float32"},
    supports=_supports_mkl_batched,
)
# After oneDNN: float32 takes it where it is built, CBLAS otherwise.
register_kernel("matmul", "cpu", _blas_matmul, dtypes=_BLAS_DTYPES, supports=_supports_blas)
register_kernel(
    "batched_matmul",
    "cpu",
    _blas_batched_matmul,
    dtypes=_BLAS_DTYPES,
    supports=_supports_blas_batched,
)
del _backend, _complex, _dtypes, _supports


__all__ = [
    "baddbmm",
    "bilinear",
    "bmm",
    "bmm_transpose",
    "matmul",
    "matmul_transpose",
]
