"""CUDA fast paths for whole-Var and frozen spatial reductions.

The generated kernel for a full reduction has every thread ``atomicAdd`` its
partial into the single output element. With the thread count the code generator
picks, that is a quarter of a million atomics contending for one address, and
they serialise: measured on an RTX 4090, ``sum`` of a float32 Var costs about
``727us`` whether the Var holds 1.2M elements or 8.4M -- the run time tracks the
atomic count, not the data. PyTorch does the same reductions in ``10-11us``.

This path reduces in two stages instead: each block folds its slice with a CUB
block reduction and writes one partial, then a single block folds the partials.
No atomics, so the result is also reproducible run to run.

Dense gradient-free FP32 H/W means use a fixed four-accumulator tree, keeping
small spatial averages reproducible across the method and root spellings.

For multidimensional CUDA inputs, a generated last-axis block fold first fuses
the pending producer into row partials, avoiding a full-sized temporary at the
opaque CUB boundary. The fast path is installed over ``Var.sum`` and
``Var.mean`` and declines when its assumptions do not hold.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from functools import lru_cache, wraps

import jittor as jt
from jittor._runtime import dispatch as _dispatch
from jittor._runtime.backend_libraries import library_resource
from jittor._runtime.dispatch import dispatch_context, optional_kernel, try_dispatch


# One partial per block, folded by a single block in stage two, so the block
# count must not exceed what one block can fold in its own strided loop. 1024
# blocks x 256 threads keeps every SM of a large GPU busy while leaving stage two
# trivial.
_BLOCKS = 1024
_THREADS = 256


# A complex64 sum folds its two float parts the same way, one after the other
# through the block's shared storage. Without it a complex sum went to the
# generated kernel's atomics: the norm of a 2^20-amplitude state was 5e-7 off
# where the float32 sum of the same magnitudes was 1e-7 off.
_COMPLEX_SRC = """
                __global__ static void full_reduce_partial(
                        const in0_type* x, float* partial, int64_t total) {{
                    typedef cub::BlockReduce<float, {threads}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    float re = 0.0f, im = 0.0f;
                    int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
                    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                                     + static_cast<int64_t>(threadIdx.x);
                         i < total; i += stride) {{
                        re += x[i].real;
                        im += x[i].imag;
                    }}
                    float fre = BlockReduce(storage).Sum(re);
                    __syncthreads();
                    float fim = BlockReduce(storage).Sum(im);
                    if (threadIdx.x == 0) {{
                        partial[2 * blockIdx.x] = fre;
                        partial[2 * blockIdx.x + 1] = fim;
                    }}
                }}

                __global__ static void full_reduce_finish(
                        const float* partial, out0_type* out, int blocks{finish_param}) {{
                    typedef cub::BlockReduce<float, {threads}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    float re = 0.0f, im = 0.0f;
                    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {{
                        re += partial[2 * i];
                        im += partial[2 * i + 1];
                    }}
                    float fre = BlockReduce(storage).Sum(re);
                    __syncthreads();
                    float fim = BlockReduce(storage).Sum(im);
                    if (threadIdx.x == 0) out[0] = out0_type(fre{scale}, fim{scale});
                }}
"""


@lru_cache(maxsize=8)
def _full_sum_cuda_cls(dtype, is_mean):
    header = f"#include <{library_resource('cub', 'home')}cub/cub.cuh>"
    # Pass divisor at runtime via CodeOp::data so varying shapes share a single
    # compiled CUB kernel instead of triggering a per-shape nvcc compile.
    finish_param = ", float divisor" if is_mean else ""
    scale = " / divisor" if is_mean else ""
    finish_arg = ", static_cast<float>(data.at(\"divisor\"))" if is_mean else ""
    is_complex = dtype == "complex64"
    parts = 2 if is_complex else 1
    kernels = (
        _COMPLEX_SRC.format(threads=_THREADS, finish_param=finish_param, scale=scale)
        if is_complex else f"""
                __global__ static void full_reduce_partial(
                        const in0_type* x, float* partial, int64_t total) {{
                    typedef cub::BlockReduce<float, {_THREADS}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    float local = 0.0f;
                    int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
                    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                                     + static_cast<int64_t>(threadIdx.x);
                         i < total; i += stride)
                        local += static_cast<float>(x[i]);
                    float folded = BlockReduce(storage).Sum(local);
                    if (threadIdx.x == 0) partial[blockIdx.x] = folded;
                }}

                __global__ static void full_reduce_finish(
                        const float* partial, out0_type* out, int blocks{finish_param}) {{
                    typedef cub::BlockReduce<float, {_THREADS}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    float local = 0.0f;
                    for (int i = threadIdx.x; i < blocks; i += blockDim.x)
                        local += partial[i];
                    float folded = BlockReduce(storage).Sum(local);
                    if (threadIdx.x == 0) out[0] = out0_type(folded{scale});
                }}
                """
    )
    cuda_src = kernels + f"""
                int64_t total = static_cast<int64_t>(in0->num);
                int64_t needed_blocks = (total + {_THREADS} - 1) / {_THREADS};
                int blocks = static_cast<int>(needed_blocks < {_BLOCKS} ? needed_blocks : {_BLOCKS});
                if (blocks < 1) blocks = 1;
                full_reduce_partial<<<blocks, {_THREADS}>>>(
                    in0_p, out1_p, total);
                full_reduce_finish<<<1, {_THREADS}>>>(out1_p, out0_p, blocks{finish_arg});
                CHECK(0 == cudaGetLastError());
                """

    class FullSumCUDA(jt.Function):
        # Each apply saves only reduction metadata. Leave the three Module
        # registration views lazy instead of allocating them on every call.
        __init__ = object.__init__

        def execute(self, x, divisor=None):
            self.input_shape = tuple(int(size) for size in x.shape)
            self.input_dtype = _jittor_dtype_name(x.dtype)
            self.divisor = divisor
            # The partials are a second output rather than scratch memory: an
            # op's outputs are the only buffers it may allocate through.
            code_data = {"divisor": float(divisor)} if is_mean else {}
            out, _partial = jt.code(
                [(1,), (_BLOCKS * parts,)],
                [dtype, "float32"],
                [x],
                cuda_header=header,
                cuda_src=cuda_src,
                data=code_data,
            )
            return out.reshape(())

        def grad(self, grad_out):
            # d(sum)/dx is one everywhere, so the incoming scalar broadcasts; a
            # mean divides it by the element count the forward already applied.
            grad = grad_out.reshape((1,) * len(self.input_shape))
            if self.divisor is not None:
                grad = grad / float(self.divisor)
            return grad.broadcast(self.input_shape).cast(self.input_dtype)

    return FullSumCUDA


def _supports_full_reduce(x, divisor=None):
    if not isinstance(x, jt.Var):
        return False
    shape = tuple(int(size) for size in x.uncertain_shape)
    if not shape or any(size <= 0 for size in shape):
        return False
    total = 1
    for size in shape:
        total *= size
    # Below roughly a block's worth of work the generated kernel is not
    # contended and a two-kernel launch is the slower choice.
    if total < 1 << 14:
        return False
    return True


@optional_kernel("nn.full_reduce", ("cuda", "corex_legacy"), dtypes=("float32", "complex64"),
                 supports=_supports_full_reduce)
def _full_reduce_cuda(x, divisor=None):
    """Fold ``x`` to a scalar; ``divisor`` turns the sum into a mean."""
    # Keep the generated producer outside the opaque Function boundary. A
    # last-axis block fold fuses expand/elementwise inputs and materializes
    # only the row partials; CUB then folds those in a fixed order. A direct
    # full-axis generated reduction would accumulate unordered global atomics.
    options = dict(jt.flags.compile_options or {})
    options.update(x.compile_options or {})
    is_mean = divisor is not None
    if (x.ndim >= 2 and dispatch_context(x).backend == "cuda"
            and jt.flags.para_opt_level >= 3
            and options.get("use_shared_reduce", 1) != 0):
        partial = jt.reduce(x, "add", [x.ndim - 1])
        if _jittor_dtype_name(x.dtype) != "complex64":
            # The block-shared fold is written for real accumulators; a
            # complex row partial keeps the generated reduction's own form.
            options.update(partial.compile_options or {})
            options["use_shared_reduce"] = 2
            partial.compile_options = options
        return _full_sum_cuda_cls(_jittor_dtype_name(x.dtype), is_mean).apply(partial, divisor=divisor)
    return _full_sum_cuda_cls(_jittor_dtype_name(x.dtype), is_mean).apply(x, divisor=divisor)


def _is_full_reduction(args, kwargs):
    """True when the call asks for one value out of the whole Var.

    Anything that names an axis, or asks for the reduced axes to be kept, is
    left to the general reduce.
    """
    if args:
        return False
    for key in ("dim", "dims", "axis"):
        if kwargs.get(key) is not None:
            return False
    return not (kwargs.get("keepdims") or kwargs.get("keepdim"))


def _spatial_reduction(args, kwargs):
    """Return keepdim for an unambiguous H/W mean, or decline the signature."""
    # Account for exactly one axis argument and at most one keep flag.
    # A second argument must be a keep flag, ruling out duplicate aliases.
    count = len(args) + len(kwargs)
    if count not in (1, 2):
        return None
    dims = args[0] if args else kwargs.get("dims", kwargs.get("dim", kwargs.get("axis")))
    if not isinstance(dims, (list, tuple)) or len(dims) != 2:
        return None
    # A sequence subclass can yield a different number of axes than len reports.
    if type(dims) not in (list, tuple):
        dims = tuple(dims)
        if len(dims) != 2:
            return None
    a, b = dims
    if type(a) is not int or type(b) is not int:
        return None
    if not ((a in (2, -2) and b in (3, -1)) or (a in (3, -1) and b in (2, -2))):
        return None
    if count == 1:
        return False
    keep = args[1] if len(args) == 2 else kwargs.get("keepdims", kwargs.get("keepdim"))
    return keep if type(keep) is bool else None


def _single_axis_reduction(ndim, args, kwargs):
    """Return ``(norm_dim, keepdim)`` for a single-axis reduction, else ``None``."""
    if ndim < 2 or len(args) > 2 or set(kwargs) - {"dim", "dims", "axis", "keepdim", "keepdims"}:
        return None
    dimensions = [kwargs[key] for key in ("dim", "dims", "axis") if key in kwargs]
    if len(dimensions) > 1 or (args and dimensions):
        return None
    raw_dim = args[0] if args else dimensions[0] if dimensions else None
    if isinstance(raw_dim, (list, tuple)):
        if len(raw_dim) != 1 or type(raw_dim[0]) is not int:
            return None
        d = raw_dim[0]
    elif type(raw_dim) is int:
        d = raw_dim
    else:
        return None
    norm_dim = d + ndim if d < 0 else d
    if norm_dim < 0 or norm_dim >= ndim:
        return None
    keeps = [kwargs[key] for key in ("keepdim", "keepdims") if key in kwargs]
    if len(keeps) > 1 or (len(args) > 1 and keeps):
        return None
    keep = args[1] if len(args) > 1 else keeps[0] if keeps else False
    if type(keep) is not bool:
        return None
    return norm_dim, keep


def _explicit_axes(x, args, kwargs):
    """Normalize only an unambiguous scalar/tuple axis and keepdim signature."""
    if len(args) > 2 or set(kwargs) - {"dim", "dims", "axis", "keepdim", "keepdims"}:
        return None
    dimensions = [kwargs[key] for key in ("dim", "dims", "axis") if key in kwargs]
    keeps = [kwargs[key] for key in ("keepdim", "keepdims") if key in kwargs]
    if len(dimensions) > 1 or (dimensions and args) or len(keeps) > 1 or (keeps and len(args) > 1):
        return None
    dims = args[0] if args else dimensions[0] if dimensions else None
    keep = args[1] if len(args) > 1 else keeps[0] if keeps else False
    if type(keep) is not bool:
        return None
    if dims is None:
        if not keep:
            return None  # the ordinary whole-Var registry owns this call
        dims = tuple(range(x.ndim))
    elif type(dims) is int:
        dims = (dims,)
    elif not isinstance(dims, (tuple, list)) or not dims or any(type(d) is not int for d in dims):
        return None
    normalized = tuple(d + x.ndim if d < 0 else d for d in dims)
    if any(not 0 <= d < x.ndim for d in normalized) or len(set(normalized)) != len(normalized):
        return None
    return normalized, keep


@lru_cache(maxsize=4)
def _has_reduction_candidate(generation, mean, explicit_cpu):
    # Four (operation, placement) pairs per registry generation. The
    # dispatcher includes wildcard kernels and invalidates on override.
    backends = ("cpu",) if explicit_cpu else ("cpu", "acl")
    return any(_dispatch._candidates("nn.full_reduce", backend)
               or _dispatch._candidates("nn.axis_reduce", backend)
               or (mean and _dispatch._candidates("nn.spatial_mean", backend))
               for backend in backends)


def _route(native, mean):
    """Route admitted whole-Var reductions and frozen spatial means.

    ``mean=True`` divides by the element count. Both entry points for a
    reduction -- the method and the root function -- get a wrapper built here,
    so the decision to take the fast path is made in exactly one place.
    """

    # An automatically placed input can still follow the active scope.
    # Probe only CPU and ACL when the build has no CUDA-style reductions.
    local_only = not (jt.compiler.is_cuda or jt.compiler.has_rocm or jt.compiler.has_corex)

    def reduce_entry(x, *args, **kwargs):
        is_var = isinstance(x, jt.Var)
        if is_var:
            explicit_cpu = x.placement_backend == 0
            if ((explicit_cpu or local_only)
                    and _dispatch.select_kernel is _dispatch._NATIVE_SELECT_OWNER
                    and _dispatch.dispatch_context is _dispatch._NATIVE_DISPATCH_CONTEXT
                    and not _has_reduction_candidate(_dispatch.generation, mean, explicit_cpu)):
                return native(x, *args, **kwargs)
            # Avoid building a generator for every accelerator reduction.
            for size in x.uncertain_shape:
                if size < 0:
                    return native(x, *args, **kwargs)
        if mean and is_var and x.ndim == 4:
            keep = _spatial_reduction(args, kwargs)
            if keep is not None:
                from .spatial_mean_cuda import _spatial_mean_cuda
                fast = _spatial_mean_cuda(x, keepdim=keep)
                if fast is not None:
                    return fast
        if (not mean and is_var
                and x.placement_backend == 1 and not x.is_finished
                and x._producer_op() == "binary.multiply"):
            axis_spec = _single_axis_reduction(x.ndim, args, kwargs)
            if axis_spec is not None:
                from .softmax_cuda import try_fused_strided_softmax_sum
                fused = try_fused_strided_softmax_sum(x, axis_spec[0], axis_spec[1])
                if fused is not None:
                    return fused
        if _is_full_reduction(args, kwargs):
            divisor = int(x.numel()) if mean and is_var else None
            if mean and divisor is None:
                return native(x, *args, **kwargs)
            fast = _full_reduce_cuda(x, divisor=divisor)
            if fast is not None:
                return fast
        elif (jt.compiler.has_rocm and jt.flags.use_cuda and is_var
              and (x.numel() >= (1 << 22)
                   or (x.ndim and x.numel() >= (1 << 19) and x.shape[-1] <= 32)
                   or (x.ndim and x.shape[-1] >= (1 << 14) and x.numel() <= 64 * x.shape[-1]))):
            explicit = _explicit_axes(x, args, kwargs)
            if explicit is not None:
                axes, keep = explicit
                fast = try_dispatch("nn.axis_reduce", x, axes, mean=mean, keepdim=keep)
                if fast is not None:
                    return fast
        return native(x, *args, **kwargs)

    reduce_entry.__doc__ = getattr(native, "__doc__", None)
    reduce_entry.__name__ = getattr(native, "__name__", "reduce_entry")
    reduce_entry._full_reduce_native = native
    return reduce_entry


def _wrap_index_select(native):
    @wraps(native)
    def index_select_entry(input, dim, indices):
        out = native(input, dim, indices)
        if (jt.flags.no_grad and isinstance(out, jt.Var)
                and isinstance(input, jt.Var) and isinstance(indices, jt.Var)
                and (dim == 0 or dim == -input.ndim)
                and input.ndim == 2 and indices.ndim == 1
                and input.placement_backend == 1 and indices.placement_backend == 1):
            from .softmax_cuda import record_pending_row_gather
            record_pending_row_gather(out, input, indices)
        return out

    index_select_entry._native_index_select = native
    return index_select_entry


def install_full_reduce_fast_path():
    """Route whole-Var ``sum``/``mean`` through the two-stage CUDA reduction.

    Installed before the backend and Torch wrappers, like the indexing layer, so
    that anything layered on top inherits it. Every call that the fast path
    declines falls through to the original binding unchanged.

    **Both** spellings are routed. This used to replace only ``Var.sum`` and
    ``Var.mean``, while ``jt.sum`` / ``jt.mean`` -- the same operation, bound
    straight from ``jittor_core.ops`` -- kept going to the generated kernel. So
    one semantic had two numerics:

        x.sum()      two-stage CUB fold, float32 accumulator, reproducible
        jt.sum(x)    a quarter-million atomicAdds into one address, and the
                     summation order (hence the last bits of the result)
                     differs between runs

    Nothing said which one a caller got; it depended on how they spelled it,
    and the two disagree in the last ulps of a large float32 sum. Routing both
    through the same wrapper makes the spelling a matter of taste again.
    """
    if getattr(jt.Var, "_full_reduce_fast_path", False):
        return
    jt.Var.sum = _route(jt.Var.sum, mean=False)
    jt.Var.mean = _route(jt.Var.mean, mean=True)
    # The root functions are separate bindings of the same op, not aliases of
    # the methods, so they need routing of their own.
    for name, is_mean in (("sum", False), ("mean", True)):
        native = getattr(jt, name, None)
        if native is None:
            continue
        setattr(jt, name, _route(native, mean=is_mean))
    if hasattr(jt.Var, "index_select"):
        jt.Var.index_select = _wrap_index_select(jt.Var.index_select)
    if hasattr(jt, "index_select"):
        jt.index_select = _wrap_index_select(jt.index_select)
    jt.Var._full_reduce_fast_path = True


__all__ = ["_full_reduce_cuda", "install_full_reduce_fast_path"]
