"""Tensor concatenation operations."""
import numpy as np
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from collections.abc import Sequence
from contextlib import contextmanager

from .._runtime.dispatch import select_kernel


_MAX_DIRECT_INPUTS = 64

#: `jittor` and `placement_scope_like` are imported lazily inside these helpers so
#: the module stays importable during jittor's own bootstrap, but concatenation
#: is one of the most-called ops in the tree and a function-local import pays the
#: import machinery on every call (nine per `torch.cat`, measured: ~10 us of pure
#: host overhead that no amount of GPU work can hide). Resolve each once instead.
_jittor = None
_placement_scope_like = None


def _jt():
    """`import jittor`, resolved on first use and then reused."""
    global _jittor
    module = _jittor
    if module is None:
        import jittor as module
        _jittor = module
    return module


def _placement_scope(x):
    """`placement_scope_like`, resolved on first use and then reused."""
    global _placement_scope_like
    fn = _placement_scope_like
    if fn is None:
        from .._core.var import placement_scope_like as fn
        _placement_scope_like = fn
    return fn(x)


@contextmanager
def _allocate_where_the_inputs_are(x):
    """Run a block where ``jt.empty`` allocates on ``x``'s device.

    Two scopes are needed, because a Var can be off the ambient device without
    any record of it:

    * :func:`placement_scope_like` covers an *explicit* placement -- a tensor
      built with ``device="cpu"`` inside a CUDA process.
    * It does not cover a tensor moved with ``.to_device(1)``, whose
      ``placement_backend`` stays -1. Concatenating device-1 tensors in a
      process whose current device is 0 then built the destination on device 0,
      and the ``setitem`` filling it was rejected by ``dispatch_context`` for
      mixing two devices (or, where the check does not reach, copied across
      devices).

    ``jt.flag_scope(device_id=...)`` is not enough for the second one:
    ``device_id`` starts at -1 and its setter ignores negative values, so the
    scope restores the flag to -1 and leaves the backend device where it left
    it. Restore it by hand instead.
    """
    jt = _jt()

    device_id = int(getattr(x, "device_id", -1))
    previous = int(jt.current_device())
    # concat has no device= override: its scratch buffer must follow the
    # inputs even inside a conflicting frontend/module placement scope.
    # placement_scope_like intentionally honors the ambient request for
    # factories such as zeros_like(..., device=...), so it is not suitable
    # here when that request refers to a different device than the inputs.
    backend = int(x.placement_backend)
    placement = jt.core._current_tensor_placement()
    target = (backend, max(device_id, 0))
    override = backend >= 0 and placement != target
    token = previous_construction = None
    if override:
        token = jt.core._set_tensor_placement(*target)
        previous_construction = jt.core._set_construction_placement(*target)
    try:
        if device_id < 0 or device_id == previous:
            yield
            return
        jt.flags.device_id = device_id
        try:
            yield
        finally:
            if previous >= 0:
                jt.flags.device_id = previous
    finally:
        if override:
            jt.core._restore_construction_placement(previous_construction)
            jt.core._reset_tensor_placement(token)


def _merge_dtypes(dtypes):
    jt = _jt()
    dtype = dtypes[0]
    for item in dtypes[1:]:
        dtype = jt.binary_dtype_infer("add", dtype, item)
    return dtype


def _empty_where_the_inputs_are(x, shape, dtype):
    """``jt.empty(shape, dtype)`` on ``x``'s device and placement.

    `_allocate_where_the_inputs_are` without entering it when it would do
    nothing -- the input already where the ambient placement and device are,
    which is every call inside a module's forward: its two generator scopes
    were a tenth of a decode step's `torch.cat`.
    """
    jt = _jt()
    if getattr(x, "_is_meta", False):
        return jt.core.meta_empty(list(shape), dtype)
    core = jt.core
    device_id = int(x.device_id)
    backend = int(x.placement_backend)
    target = (backend, max(device_id, 0))
    if ((backend < 0 or core._current_tensor_placement() == target)
            and (device_id < 0 or device_id == int(jt.current_device()))):
        return jt.empty(shape, dtype=dtype)
    with _allocate_where_the_inputs_are(x):
        return jt.empty(shape, dtype=dtype)


def _concat_direct(arr, dim, dtype):
    output_shape = list(arr[0].shape)
    output_shape[dim] = sum(value.shape[dim] for value in arr)
    # Allocate where the inputs are: `jt.empty` follows the ambient placement
    # and device, so concatenating tensors that are on neither puts the
    # destination on the ambient device and dispatch_context rejects every
    # setitem below.
    # The destination contributes no gradient; setitem retains the real inputs'
    # edges and must not inherit a trainable leaf from this scratch allocation.
    output = _empty_where_the_inputs_are(arr[0], output_shape, dtype).stop_grad()
    slices = [slice(None)] * len(output_shape)
    offset = 0
    for value in arr:
        # An empty slice still carries a gradient edge to its source.
        if value.shape[dim] == 0 and (_jt().flags.no_grad or value.is_stop_grad()):
            continue
        slices[dim] = slice(offset, offset + value.shape[dim])
        output = output.setitem(tuple(slices), value)
        offset += value.shape[dim]
    return output


#: Inputs `_concat_fused` takes on: one nested select per input boundary.
_MAX_FUSED_INPUTS = 4
_MAX_HOST_FUSED_ELEMENTS = 4096
_MAX_METADATA_FUSED_ELEMENTS = 8192


def _concat_fused(arr, dim, dtype, *, allow_pending=False):
    """The concatenation as an elementwise select, or None.

    Used while a graph is captured for replay (see `concat`).

    For inputs that cost nothing to read -- tensors in memory, views of them,
    and elementwise unary ops of either (`-x2` in RoPE's
    `cat((-x2, x1), -1)`): each becomes a reindex of the output's index space
    and the pieces are chosen by position, all of it fusable, so the result
    is computed inside the kernel that reads it instead of written out by one
    kernel per input first. A unary op is applied after its input's reindex;
    the select never picks what a reindex reads out of range, so the op's value
    there is never used. Anything heavier stays with `_concat_bounded`, where
    each input is computed straight into its slice.
    """
    # Capture uses auxiliary bounds and index tensors. Like the eager
    # destination, these must follow the inputs even under a conflicting
    # module/frontend placement scope (e.g. host position IDs in a CUDA VLM).
    if getattr(arr[0], "_is_meta", False):
        return None
    with _allocate_where_the_inputs_are(arr[0]):
        jt = _jt()
        if not 2 <= len(arr) <= _MAX_FUSED_INPUTS:
            return None
        small_host_prefix = (jt.flags.no_grad and int(arr[0].placement_backend) == 0
                             and sum(value.numel() for value in arr) <= _MAX_HOST_FUSED_ELEMENTS)
        sources = []
        for value in arr:
            if not isinstance(value, jt.Var) or value.shape[dim] == 0:
                return None
            ops = []
            base = value
            while True:
                name = base._producer_unary()
                if not name:
                    break
                ops.append(name)
                base = base._input(0)
            # Host-prefix replay accepts value-producing operations and views.
            # The direct concat instead starts with scratch storage and writes
            # each slice. Bound extra work when the inputs themselves compute.
            if not (small_host_prefix or allow_pending) and not base._producer_is_view():
                return None
            sources.append((base, ops[::-1], int(value.shape[dim])))
        out_shape = list(arr[0].shape)
        out_shape[dim] = sum(size for _, _, size in sources)
        rank = len(out_shape)
        pieces, starts = [], []
        offset = 0
        for base, ops, size in sources:
            # The bounds are read from a small array rather than spelled into
            # the index expressions: those are part of the kernel's key, and a
            # concatenation whose sizes move every call -- `generate` appending a
            # token to `input_ids` -- compiled a new kernel for every token.
            bounds = jt.array(np.array([offset, offset + size], dtype="int32"))
            index = ["i%d" % d for d in range(rank)]
            index[dim] = "i%d-@e0(0)" % dim
            piece = base.reindex(out_shape, index, overflow_conditions=[
                "i%d<@e0(0)" % dim, "i%d>=@e0(1)" % dim], extras=[bounds])
            for name in ops:
                piece = jt.unary(piece, name)
            if _jittor_dtype_name(piece.dtype) != _jittor_dtype_name(dtype):
                piece = piece.cast(dtype)
            pieces.append(piece)
            starts.append(offset)
            offset += size
        position = jt.index(out_shape, dim)
        result = pieces[-1]
        for k in range(len(pieces) - 2, -1, -1):
            result = jt.ternary(position < starts[k + 1], pieces[k], result)
        return result


def _concat_bounded(arr, dim, dtype):
    level = list(arr)
    while len(level) > _MAX_DIRECT_INPUTS:
        next_level = []
        for start in range(0, len(level), _MAX_DIRECT_INPUTS):
            output = _concat_direct(
                level[start:start + _MAX_DIRECT_INPUTS], dim, dtype)
            output.stop_fuse()
            next_level.append(output)
        level = next_level
    return _concat_direct(level, dim, dtype)


def concat(arr, dim=0):
    """Concatenate a sequence of Vars along ``dim``."""
    jt = _jt()
    # Any integer, NumPy's included (``np.stack(..., axis=np.int64(0))``
    # spelled through torch): NanoVector indexing accepts only Python ints.
    import operator
    dim = operator.index(dim)

    # `amp_reg=4` here was an ASSIGNMENT, not a bit set: for the whole body it
    # replaced whatever AMP policy the caller had configured with "keep_reduce
    # and nothing else". concat is one of the most-called ops in the tree, so
    # under `auto_mixed_precision_level=6` (prefer16|array_prefer|keep_reduce|
    # keep_white) every concat silently dropped three of those four bits, and
    # the merged output dtype came back float32 in the middle of a float16
    # graph. Nothing reported it; the extra casts just showed up in the profile.
    #
    # The bit itself is vestigial: `keep_reduce` only reaches
    # `reduce_dtype_infer`, and this function creates no reduce -- it is an
    # `empty` plus a chain of `setitem`. It is OR-ed in rather than dropped so
    # that this commit changes exactly one thing, the clobbering; and the scope
    # is entered only when the bit is not already set.
    # `_concat_direct` built natively (`_fast_cat`): same empty and setitems,
    # without the frames. It declines (NotImplemented) for anything that path
    # would treat differently -- mixed dtypes, an empty or unsigned input, a
    # foreign device, a capture in progress, a registered concat kernel -- and
    # is only asked when nothing reroutes the setitems either: no registered
    # setitem kernel, and either ambient placement or explicit CUDA placement.
    # Explicit CPU and other accelerator placements retain the Python scope
    # that follows the input. Nor is it asked under a mixed-precision policy:
    # the destination below is created under it and may take another
    # dtype than the inputs', where the native one keeps theirs; with none set,
    # the bit the scope below adds only concerns reductions, and there are none.
    # Fast-fail NHWC channel concatenation (dim=1): keep dense NHWC storage
    # across `torch.cat(..., dim=1)` instead of reading NHWC with strided NCHW
    # gathers and breaking channels-last layout for downstream cuDNN convs.
    if (type(dim) is int and (dim == 1 or dim == -3)
            and (type(arr) is list or type(arr) is tuple) and len(arr) >= 2
            and jt.flags.no_grad and not jt.flags.amp_reg):
        first = arr[0]
        if (isinstance(first, jt.Var) and first.ndim == 4
                and not getattr(first, "_is_meta", False)
                and any(isinstance(v, jt.Var) and not v._storage_is_contiguous() for v in arr)):
            from jittor.backends.cuda.kernels.misc.concat_cuda import (
                try_concat_nhwc_channels_cuda,
            )
            nhwc_out = try_concat_nhwc_channels_cuda(arr)
            if nhwc_out is not None:
                return nhwc_out
    native = getattr(select_kernel, "_native_concat", None)
    if native is not None and type(dim) is int and (type(arr) is list or type(arr) is tuple) \
            and 2 <= len(arr) <= _MAX_DIRECT_INPUTS and not jt.flags.amp_reg:
        first = arr[0]
        placement = int(first.placement_backend)
        # BackendId::Cuda is 1. The explicit placement is the dispatch
        # decision itself, so no compiler/backend flag may be consulted here.
        ambient = jt.core._current_tensor_placement()
        # The native destination follows ambient construction placement. A
        # conflicting explicit input must take the scoped Python path, just
        # like an explicitly CPU-placed input already does.
        conflicting = (placement >= 0 and ambient is not None and ambient[0] >= 0
                       and ambient != (placement, max(int(first.device_id), 0)))
        native_placement = (placement < 0 or placement == 1 or placement == 2) and not conflicting
        if isinstance(first, jt.Var) and native_placement \
                and not select_kernel._is_registered("tensor.setitem"):
            out = native(arr, dim)
            if out is not NotImplemented:
                if len(arr) == 2 and (dim == -1 or dim == len(first.shape) - 1):
                    jt.core._try_tag_rotate_half(out, arr[0], arr[1], dim)
                return out
    amp_reg = jt.flags.amp_reg
    keep_reduce = jt.amp_flags.keep_reduce
    if amp_reg & keep_reduce:
        return _concat(jt, arr, dim)
    with jt.flag_scope(amp_reg=amp_reg | keep_reduce):
        return _concat(jt, arr, dim)


def _detect_rotate_half_source(arr, dim):
    """Return ``x`` when ``arr`` is ``(-x[..., half:], x[..., :half])`` along the last axis."""
    if len(arr) != 2:
        return None
    return _jt().core._rotate_half_source(arr[0], arr[1], dim)


_tracing = None


def _concat(jt, arr, dim):
    if not isinstance(arr, Sequence):
        raise TypeError("concat arr needs to be a tuple or list")
    if len(arr) == 0:
        raise ValueError("need at least one array to concat")

    base_shape = list(arr[0].shape)
    base_dim = len(base_shape)
    if dim < 0:
        dim += base_dim
    if dim < 0 or dim >= base_dim:
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            "[{}, {}], but got {})".format(-base_dim, base_dim - 1, dim)
        )

    dtypes = []
    for index, value in enumerate(arr):
        shape = value.shape
        if len(shape) != base_dim:
            raise jt.JittorShapeError(
                "concat: expected every var to have {} dims like var 0 {}, but "
                "var {} has {} dims (shape {})".format(
                    base_dim, base_shape, index, len(shape), list(shape)))
        for axis in range(base_dim):
            if axis != dim and shape[axis] != base_shape[axis]:
                # Torch's wording, which the old message had copied with the
                # dim where the position in the list belongs.
                raise jt.JittorShapeError(
                    "Sizes of vars must match except in dimension {}. "
                    "Expected size {} but got size {} for var number {} in "
                    "the list (shapes {} and {}).".format(
                        dim, base_shape[axis], shape[axis], index,
                        base_shape, list(shape)))
        dtypes.append(_jittor_dtype_name(value.dtype))

    dtype = _merge_dtypes(dtypes)
    # Keep small integral metadata joins transparent to guarded scalar and
    # predicate evaluation during step tracing. An opaque CodeOp prevents
    # proving that a generated attention mask is input-independent.
    if (jt.flags.keep_graph == 2 and jt.flags.no_grad
            and _jittor_dtype_name(dtype).startswith(('int', 'uint', 'bool'))
            and sum(value.numel() for value in arr) <= _MAX_METADATA_FUSED_ELEMENTS
            and jt.core.dispatch_context(arr)[0] == 'rocm'):
        fused = _concat_fused(arr, dim, dtype, allow_pending=True)
        if fused is not None:
            return fused
    kernel = select_kernel("tensor.concat", arr, dim)
    if kernel is not None:
        inputs = tuple(value if _jittor_dtype_name(value.dtype) == _jittor_dtype_name(dtype) else value.cast(dtype)
                       for value in arr)
        result = kernel(inputs, dim)
        if result is not None:
            if len(inputs) == 2 and dim == len(inputs[0].shape) - 1:
                import sys as _sys
                acl_mod = _sys.modules.get("jittor.backends.acl.kernels.tensor")
                if acl_mod is not None and kernel is getattr(acl_mod, "_ORIG_CONCAT", None):
                    jt.core._try_tag_rotate_half(result, inputs[0], inputs[1], dim)
            return result
    return _concat_after_kernel(arr, dim, dtype)


def _concat_after_kernel(arr, dim, dtype):
    """Resume validated concat after kernel selection, without trying it twice.

    The Python owner and the native Torch fast path both enter with normalized
    dimensions, a resolved dtype, and the caller's AMP policy plus keep_reduce.
    """
    global _tracing
    # Only for a graph being captured to replay: the select costs more
    # to build than the slice copies it replaces, which an eager call pays
    # every time -- Qwen3 greedy decoding, host-bound, went 3.80 -> 4.22 s
    # -- and a replay never pays again.
    if _tracing is None:
        from .._runtime.step_capture import tracing as _tracing
    if _tracing():
        if _jt().flags.no_grad and len(arr) == 2 and all(
                _jittor_dtype_name(value.dtype) == _jittor_dtype_name(dtype) for value in arr):
            from jittor.backends.cuda.kernels.misc import concat_cuda as _concat_cuda  # noqa: F401
            kernel = select_kernel("tensor.concat.strided_inference", arr, dim)
            if kernel is not None:
                packed = kernel(arr, dim)
                if packed is not None:
                    return packed
        fused = _concat_fused(arr, dim, dtype)
        if fused is not None:
            if len(arr) == 2 and dim == len(arr[0].shape) - 1:
                _jt().core._try_tag_rotate_half(fused, arr[0], arr[1], dim)
            return fused
    if (len(arr) >= 3
            and not select_kernel._is_registered("tensor.setitem")):
        jt = _jt()
        first = arr[0]
        if (isinstance(first, jt.Var)
                and not getattr(first, "_is_meta", False)
                and first.placement_backend != 0):
            dev_id = int(first.device_id)
            if (dev_id < 0 or dev_id == int(jt.current_device())) and (
                len(arr) > _MAX_DIRECT_INPUTS
                or all(isinstance(v, jt.Var) and not getattr(v, "_is_meta", False)
                       and v._storage_is_contiguous() for v in arr)
            ):
                dtype_name = _jittor_dtype_name(dtype)
                inputs = [
                    v if _jittor_dtype_name(v.dtype) == dtype_name else v.cast(dtype_name)
                    for v in arr
                ]
                from .._runtime.dispatch import backend_op
                fast = backend_op("cat_n")(inputs, dim)
                if fast is not None:
                    return fast
    out = _concat_bounded(arr, dim, dtype)
    if len(arr) == 2 and dim == len(arr[0].shape) - 1:
        _jt().core._try_tag_rotate_half(out, arr[0], arr[1], dim)
    return out


cat = concat

__all__ = ["cat", "concat"]
