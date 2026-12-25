"""CUDA tensor kernels; CPU fallback sources are supplied by native callers."""

from functools import lru_cache
import weakref

import jittor as jt
import numpy as np

from .cdist_cuda import cdist_l2_cuda, supports_cdist_l2
from .topk_cuda import supports_wide_topk, wide_topk_cuda

from jittor._runtime.dispatch import optional_kernel, register_kernel
from jittor._runtime import step_capture
from jittor._runtime.backend_libraries import get_library_ops
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad, _stop_grad_outputs


register_kernel("tensor.cdist", "cuda", cdist_l2_cuda, supports=supports_cdist_l2)
register_kernel("tensor.topk", "cuda", wide_topk_cuda, supports=supports_wide_topk)

_CUDA_CODE_BACKENDS = ("cuda", "rocm_legacy", "corex_legacy")


_COLLECTIVE_PACK_HEADER = r'''
template <typename T>
struct PackSegment {
    const T* source;
    T* target;
    int64_t length;
    int64_t first_block;
};

template <typename T>
struct PackLaunch {
    PackSegment<T> segments[pack_segment_count];
};

template <typename T>
__global__ static void pack_flat_kernel(PackLaunch<T> launch, int64_t block_count) {
    constexpr int threads = 256;
    constexpr int vec = 16 / sizeof(T);
    constexpr int per_block = threads * vec;
    int segment = 0;
    for (int64_t block = blockIdx.x; block < block_count; block += gridDim.x) {
        while (segment + 1 < pack_segment_count && launch.segments[segment + 1].first_block <= block)
            ++segment;
        const auto& item = launch.segments[segment];
        const auto start = (block - item.first_block) * per_block;
        const auto index = start + threadIdx.x * vec;
        if (vec > 1 && ((reinterpret_cast<uintptr_t>(item.source) | reinterpret_cast<uintptr_t>(item.target)) & 15) == 0) {
            if (index + vec <= item.length)
                reinterpret_cast<uint4*>(item.target)[index / vec] =
                    reinterpret_cast<const uint4*>(item.source)[index / vec];
            else
                for (int lane = 0; lane < vec && index + lane < item.length; ++lane)
                    item.target[index + lane] = item.source[index + lane];
        } else {
            for (int lane = 0; lane < vec; ++lane) {
                const auto element = start + threadIdx.x + lane * threads;
                if (element < item.length) item.target[element] = item.source[element];
            }
        }
    }
}
'''

_COLLECTIVE_PACK_SOURCE = r'''
constexpr int vec_per_block = 256 * (16 / sizeof(in0_type));
PackLaunch<in0_type> launch;
int64_t offset = 0, blocks = 0;
@for(part, 0, IN_SIZE,
    const int64_t count@part = in@part@@_shape0;
    launch.segments[@part].source = in@part@@_p;
    launch.segments[@part].target = out0_p + offset;
    launch.segments[@part].length = count@part;
    launch.segments[@part].first_block = blocks;
    offset += count@part;
    blocks += (count@part + vec_per_block - 1) / vec_per_block;
)
if (blocks) pack_flat_kernel<in0_type><<<std::min<int64_t>(blocks, 65535), 256>>>(launch, blocks);
'''


@optional_kernel("collective.pack_flat", "cuda", dtypes=("float32", "bfloat16", "float16"),
                 supports=lambda parts: 2 <= len(parts) <= 96 and
                 not _output_requires_grad(parts) and
                 all(part.ndim == 1 and part.dtype == parts[0].dtype
                     and part._storage_is_contiguous() for part in parts))
def _pack_flat_collective_cuda(parts):
    header = f"constexpr int pack_segment_count = {len(parts)};\n" + _COLLECTIVE_PACK_HEADER
    return jt.code([sum(part.numel() for part in parts)], parts[0].dtype, parts,
                   cuda_header=header, cuda_src=_COLLECTIVE_PACK_SOURCE)


_REPEAT_VALIDATE_CUDA_HEADER = '''
#include <stdint.h>
#include "runtime/graph_capture.h"
template <typename R>
static inline void jt_validate_repeat_counts(
    const R* offsets_p,
    const R* min_rep_p,
    int n,
    int64_t expected_out) {
    if (jittor::graph_capture_recording) {
        jittor::graph_capture_refuse("repeat_interleave validates repeats and output_size on the host");
        return;
    }
    R total_raw = 0, min_raw = 0;
    cudaError_t e1 = cudaMemcpyAsync(
        &total_raw, offsets_p + (n - 1), sizeof(R),
        cudaMemcpyDeviceToHost, cudaStreamPerThread);
    cudaError_t e2 = cudaMemcpyAsync(
        &min_raw, min_rep_p, sizeof(R),
        cudaMemcpyDeviceToHost, cudaStreamPerThread);
    cudaError_t e3 = cudaStreamSynchronize(cudaStreamPerThread);
    if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) {
        LOGf << "repeat_interleave: CUDA validation memcpy failed";
    }
    int64_t total_val = (int64_t)total_raw;
    int64_t min_val = (int64_t)min_raw;
    if (min_val < 0) {
        LOGf << "repeat_interleave: repeats must be nonnegative";
    }
    if (total_val != expected_out) {
        LOGf << "repeat_interleave: output_size (" << expected_out
             << ") does not match expected size (" << total_val << ")";
    }
}
'''


def _prepare_cuda_repeat_offsets(x, repeats, dim, output_size):
    """Build lazy CUDA prefix sums and min-count Vars with zero Python host sync."""
    from jittor._core.var import device_scope_like
    out0 = int(output_size)
    if out0 < 0:
        raise RuntimeError(f"repeat_interleave: output_size ({out0}) must be non-negative")
    if _jittor_dtype_name(repeats.dtype) not in (
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"
    ):
        raise RuntimeError(
            f"repeat_interleave: repeats must be an integer tensor, got {repeats.dtype}"
        )
    n = int(x.shape[dim])
    rep = repeats.reshape(-1).int64()
    if int(rep.shape[0]) == 1 and n != 1:
        rep = rep.broadcast((n,))
    if int(rep.shape[0]) != n:
        raise ValueError(
            f"repeat_interleave: repeats length {int(rep.shape[0])} != dim size {n}"
        )
    if n == 0:
        if out0 != 0:
            raise RuntimeError(
                f"repeat_interleave: output_size ({out0}) does not match expected size (0)"
            )
        return None, None
    if rep.device_id != x.device_id:
        rep = rep.to_device(x.device_id)
    with device_scope_like(x):
        offsets = rep.cumsum(0)
        min_rep = jt.reduce(rep, "minimum", 0).reshape((1,))
        return offsets, min_rep


def _validate_cuda_repeat_zero_anchor(x, repeats, dim):
    """Return a lazy 0-element anchor Var whose execution validates repeats sum == 0."""
    from jittor._core.var import device_scope_like
    offsets, min_rep = _prepare_cuda_repeat_offsets(x, repeats, dim, 0)
    if offsets is None:
        return None
    with device_scope_like(x):
        token = jt.code(
            [1],
            "int64",
            [offsets, min_rep],
            cuda_header=_REPEAT_VALIDATE_CUDA_HEADER,
            cuda_src='''
            @alias(offsets, in0)
            @alias(min_rep, in1)
            @alias(out, out0)
            const int n = offsets_shape0;
            jt_validate_repeat_counts(offsets_p, min_rep_p, n, 0);
            cudaError_t em = cudaMemsetAsync(out_p, 0, sizeof(int64_t), cudaStreamPerThread);
            if (em != cudaSuccess) LOGf << "repeat_interleave: CUDA memset failed";
            ''',
            cpu_src='''
            @alias(offsets, in0)
            @alias(min_rep, in1)
            @alias(out, out0)
            const int n = offsets_shape0;
            if ((int64_t)min_rep_p[0] < 0) LOGf << "repeat_interleave: repeats must be nonnegative";
            if ((int64_t)offsets_p[n - 1] != 0) LOGf << "repeat_interleave: output_size (0) does not match expected size (" << (int64_t)offsets_p[n - 1] << ")";
            out_p[0] = 0;
            ''',
        )
        anchor_shape = [1 if d != dim else 0 for d in range(x.ndim)]
        return token[:0].cast(x.dtype).reshape(anchor_shape)


@optional_kernel("misc.repeat_interleave_dim0", _CUDA_CODE_BACKENDS,
                 supports=lambda x, repeats, dim, output_size, cpu_source=None: (
                     isinstance(repeats, jt.Var) and dim == 0
                     and output_size is not None
                     and int(output_size) > 0
                     and not _output_requires_grad((x,))))
def _repeat_interleave_dim0_cuda(x, repeats, dim, output_size, cpu_source=None):
    # int64 throughout. This used to cast the counts to int32, prefix-sum
    # them in int32 and index the output with an `int`, and cover that with
    # `assert output_size <= 2147483647` -- so the one case the fast path
    # could not do was refused rather than computed. Counting in int64
    # costs a wider prefix sum over one small vector and removes the limit.
    out0 = int(output_size)
    offsets, min_rep = _prepare_cuda_repeat_offsets(x, repeats, 0, out0)
    inner = int(np.prod(x.shape[1:])) if x.ndim > 1 else 1
    out_shape = list(x.shape)
    out_shape[0] = out0
    return jt.code(
        out_shape,
        x.dtype,
        [x, offsets, min_rep],
        cuda_header=_REPEAT_VALIDATE_CUDA_HEADER + '''
        template <typename X, typename R, typename O>
        __global__ void repeat_interleave_dim0_kernel(
            const X* __restrict__ x,
            const R* __restrict__ offsets,
            O* __restrict__ out,
            int64_t total,
            int n,
            int64_t inner) {
            int64_t linear = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            int64_t stride = (int64_t)blockDim.x * gridDim.x;
            for (; linear < total; linear += stride) {
                // out_row and the offsets it is compared against are the
                // two quantities that count *outputs*, so they are the two
                // that leave int32 first.
                int64_t out_row = linear / inner;
                int lo = 0, hi = n - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if ((int64_t)offsets[mid] > out_row) hi = mid;
                    else lo = mid + 1;
                }
                out[linear] = (O)x[(int64_t)lo * inner + (linear % inner)];
            }
        }
        ''',
        cuda_src=f'''
        @alias(x, in0)
        @alias(offsets, in1)
        @alias(min_rep, in2)
        @alias(out, out0)
        const int64_t total = out->num;
        const int n = x_shape0;
        const int64_t out_rows = out_shape0;
        const int64_t inner = {inner};
        jt_validate_repeat_counts(offsets_p, min_rep_p, n, out_rows);
        if (total > 0) {{
            int threads = 256;
            int blocks = (int)((total + threads - 1) / threads);
            if (blocks > 4096) blocks = 4096;
            repeat_interleave_dim0_kernel<x_type, offsets_type, out_type>
                <<<blocks, threads, 0, cudaStreamPerThread>>>(x_p, offsets_p, out_p, total, n, inner);
        }}
        ''',
        cpu_src=cpu_source() if cpu_source is not None else ""
    )


@optional_kernel("misc.repeat_interleave_indices", _CUDA_CODE_BACKENDS,
                 supports=lambda x, repeats, dim, output_size: (
                     isinstance(repeats, jt.Var) and output_size is not None
                     and int(output_size) > 0))
def _repeat_interleave_indices_cuda(x, repeats, dim, output_size):
    """Build 1-D int64 gather indices on-device without a host `.tolist()` sync."""
    from jittor._core.var import device_scope_like
    out0 = int(output_size)
    offsets, min_rep = _prepare_cuda_repeat_offsets(x, repeats, dim, out0)
    with device_scope_like(x):
        return jt.code(
            [out0],
            "int64",
            [offsets, min_rep],
            cuda_header=_REPEAT_VALIDATE_CUDA_HEADER + '''
            template <typename R, typename O>
            __global__ void repeat_interleave_indices_kernel(
                const R* __restrict__ offsets,
                O* __restrict__ out,
                int64_t total,
                int n) {
                int64_t out_row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                int64_t stride = (int64_t)blockDim.x * gridDim.x;
                for (; out_row < total; out_row += stride) {
                    int lo = 0, hi = n - 1;
                    while (lo < hi) {
                        int mid = (lo + hi) >> 1;
                        if ((int64_t)offsets[mid] > out_row) hi = mid;
                        else lo = mid + 1;
                    }
                    out[out_row] = (O)lo;
                }
            }
            ''',
            cuda_src=f'''
            @alias(offsets, in0)
            @alias(min_rep, in1)
            @alias(out, out0)
            const int64_t total = out->num;
            const int n = offsets_shape0;
            jt_validate_repeat_counts(offsets_p, min_rep_p, n, {out0}LL);
            int threads = 256;
            int blocks = (int)((total + threads - 1) / threads);
            if (blocks > 4096) blocks = 4096;
            repeat_interleave_indices_kernel<offsets_type, out_type>
                <<<blocks, threads>>>(offsets_p, out_p, total, n);
            ''',
            cpu_src=f'''
            @alias(offsets, in0)
            @alias(min_rep, in1)
            @alias(out, out0)
            int64_t total = out->num;
            int n = offsets_shape0;
            if ((int64_t)min_rep_p[0] < 0) LOGf << "repeat_interleave: repeats must be nonnegative";
            if ((int64_t)offsets_p[n - 1] != {out0}LL) LOGf << "repeat_interleave: output_size ({out0}) does not match expected size (" << (int64_t)offsets_p[n - 1] << ")";
            for (int64_t out_row = 0; out_row < total; ++out_row) {{
                int lo = 0, hi = n - 1;
                while (lo < hi) {{
                    int mid = (lo + hi) >> 1;
                    if ((int64_t)offsets_p[mid] > out_row) hi = mid;
                    else lo = mid + 1;
                }}
                out_p[out_row] = (int64_t)lo;
            }}
            ''',
        )


# This copy kernel uses only portable CodeOp indexing and a HIP-compatible
# launch. Register it for native ROCm independently of the other CUDA kernels.
@optional_kernel("misc.stack_no_grad", (*_CUDA_CODE_BACKENDS, "rocm"))
def _stack_no_grad_cuda_fast(xs, dim, cpu_source=None):
    if _output_requires_grad(xs):
        return None
    n = len(xs)
    if (4 <= n <= 32 and getattr(getattr(jt, 'compiler', None), 'has_rocm', False)
            and all(isinstance(x, jt.Var) for x in xs)
            and jt.core.dispatch_context(xs)[0] == 'rocm'):
        from jittor.backends.rocm.kernels.concatenation import stack
        result = stack(xs, dim)
        if result is not None:
            return result
    if n >= 4 and jt.flags.no_grad and not jt.flags.amp_reg:
        last = xs[-1]
        if isinstance(last, jt.Var) and not last.is_finished and last.ndim == 2:
            from jittor.backends.cuda.kernels.nn.ssm_scan_cuda import try_linear_scan_stack
            fused_scan = try_linear_scan_stack(xs, dim)
            if fused_scan is not None:
                return fused_scan
    if not 2 <= n <= 4:
        return None
    for x in xs:
        if not isinstance(x, jt.Var) or getattr(x, "_jittor_torch_force_cpu", False):
            return None
    base_shape = list(xs[0].shape)
    base_dtype = xs[0].dtype
    for x in xs[1:]:
        if list(x.shape) != base_shape or x.dtype != base_dtype:
            return None
    if dim < 0:
        dim += len(base_shape) + 1
    if dim < 0 or dim > len(base_shape):
        return None

    out_shape = base_shape[:dim] + [n] + base_shape[dim:]
    suffix = 1
    for size in base_shape[dim:]:
        suffix *= int(size)
    input_total = 1
    for size in base_shape:
        input_total *= int(size)
    if input_total == 0 or suffix == 0 or any(size < 0 for size in base_shape):
        return None
    # On ROCm, preserve the lazy graph for a pair interleaved on the last
    # axis when a narrow strided input would otherwise need a separate copy.
    if (n == 2 and dim == len(base_shape) and jt.compiler.has_rocm
            and (step_capture.tracing() or step_capture.active())
            and jt.flags.use_cuda and not jt.flags.amp_reg
            and any(not x._storage_is_contiguous() for x in xs)):
        from jittor._core.dtypes import dtype_name
        backend, device = jt.core.dispatch_context(xs)
        ambient = jt.core._current_tensor_placement()
        placement = int(xs[0].placement_backend)
        if (backend == 'rocm' and device == jt.current_device()
                and (ambient is None or ambient == (placement, device))
                and dtype_name(base_dtype) in ('float16', 'bfloat16', 'float32')):
            indices = [f'i{axis}' for axis in range(len(base_shape))]
            first, second = [x.reindex(out_shape, indices) for x in xs]
            return _stop_grad_outputs(jt.ternary(jt.index(out_shape, dim) == 0, first, second))
    dense = [x if x._storage_is_contiguous() else x.contiguous() for x in xs]
    flat_inputs = dense if len(base_shape) == 1 else [x.reshape([-1]) for x in dense]
    key = (n, cpu_source)
    sources = _STACK_SOURCES.get(key)
    if sources is None:
        if len(_STACK_SOURCES) >= 256:
            _STACK_SOURCES.clear()
        sources = _STACK_SOURCES[key] = _stack_sources(n, cpu_source)
    cuda_src, cpu_src = sources
    return _stop_grad_outputs(jt.code(
        [input_total * n], base_dtype, flat_inputs,
        cuda_src=cuda_src, cpu_src=cpu_src,
        data={"suffix": int(suffix)}).reshape(out_shape))


# (n, cpu_source) -> (cuda_src, cpu_src) of the stack kernel. `suffix` is
# passed at runtime via CodeOp `data["suffix"]` so varying sequence lengths do
# not recompile a new kernel per shape.
_STACK_SOURCES = {}


def _stack_sources(n, cpu_source):
    write_lines = "\n".join(
        f"            @out(base_out + {i} * suffix + rem) = @in{i}(iid);"
        for i in range(n)
    )
    cuda_src = f"""
    __global__ void stack_kernel(@ARGS_DEF, index_t suffix) {{
        @PRECALC
        index_t tid = blockIdx.x * blockDim.x + threadIdx.x;
        index_t step = blockDim.x * gridDim.x;
        for (index_t iid = tid; iid < in0_shape0; iid += step) {{
            index_t prefix = iid / suffix;
            index_t rem = iid - prefix * suffix;
            index_t base_out = prefix * ({n} * suffix);
{write_lines}
        }}
    }}
    const index_t suffix = (index_t)data["suffix"];
    int block = 256;
    int grid = (in0_shape0 + block - 1) / block;
    if (grid > 65535) grid = 65535;
    stack_kernel<<<grid, block>>>(@ARGS, suffix);
    """
    cpu_src = cpu_source(n, write_lines) if cpu_source is not None else ""
    return cuda_src, cpu_src


def _unbind_cuda_source(n, suffix, write_lines):
    output = f"out{n - 1}_p"
    for i in range(n - 2, -1, -1):
        output = f"part == {i} ? out{i}_p : {output}"
    output_ptrs = " | ".join(f"(size_t)out{i}_p" for i in range(n))
    header = f"""
    namespace jittor {{
    template<typename Pack>
    __global__ static void unbind_packed_kernel(@ARGS_DEF) {{
        constexpr index_t width = sizeof(Pack) / sizeof(in0_type);
        constexpr index_t chunk = {suffix} / (width ? width : 1);
        if constexpr (width > 1 && chunk > 0) {{
            const index_t tile = blockIdx.x / {n};
            const index_t part = blockIdx.x - tile * {n};
            const Pack* packed = reinterpret_cast<const Pack*>(in0_p) + part * chunk;
            Pack* out = reinterpret_cast<Pack*>({output});
            const index_t total = out0_shape0 / width;
            const index_t step = blockDim.x * (gridDim.x / {n});
            for (index_t oid = tile * blockDim.x + threadIdx.x;
                 oid < total; oid += step) {{
                const index_t prefix = oid / chunk;
                const index_t base_in = oid + prefix * (({n} - 1) * chunk);
                out[oid] = packed[base_in];
            }}
        }}
    }}
    __global__ static void unbind_kernel(@ARGS_DEF) {{
        @PRECALC
        const index_t step = blockDim.x * gridDim.x;
        constexpr index_t suffix = {suffix};
        for (index_t oid = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
             oid < out0_shape0; oid += step) {{
            const index_t prefix = oid / suffix;
            const index_t base_in = oid + prefix * (({n} - 1) * suffix);
{write_lines}
        }}
    }}
    }} // namespace jittor
    """
    source = f"""
    constexpr int block = 256;
    constexpr int width16 = 16 / sizeof(in0_type);
    constexpr int width8 = 8 / sizeof(in0_type);
    const size_t alignment = (size_t)in0_p | {output_ptrs};
    if (width16 > 1 && {suffix} % width16 == 0 && (alignment & 15) == 0) {{
        const int grid = std::min<index_t>((out0_shape0 / width16 - 1) / block + 1, 65535);
        unbind_packed_kernel<uint4><<<grid * {n}, block>>>(@ARGS);
    }} else if (width8 > 1 && {suffix} % (width8 ? width8 : 1) == 0 && (alignment & 7) == 0) {{
        const int grid = std::min<index_t>((out0_shape0 / (width8 ? width8 : 1) - 1) / block + 1, 65535);
        unbind_packed_kernel<uint2><<<grid * {n}, block>>>(@ARGS);
    }} else {{
        const int grid = std::min<index_t>((out0_shape0 - 1) / block + 1, 65535);
        unbind_kernel<<<grid, block>>>(@ARGS);
    }}
    """
    return header, source


@optional_kernel("misc.unbind_no_grad", _CUDA_CODE_BACKENDS)
def _unbind_no_grad_cuda_fast(x, dim, cpu_source=None):
    if _output_requires_grad(x):
        return None
    if not isinstance(x, jt.Var) or getattr(x, "_jittor_torch_force_cpu", False):
        return None
    # Flattening a strided source materializes it before the copy kernel
    # below copies it again. Native indexing can retain each slice's storage
    # strides directly, including a permuted packed Q/K/V tensor.
    if not x._storage_is_contiguous():
        return None
    shape = list(x.shape)
    if not shape:
        return None
    if dim < 0:
        dim += len(shape)
    if dim < 0 or dim >= len(shape):
        return None
    n = int(shape[dim])
    if n not in (2, 3):
        return None
    out_shape = shape[:dim] + shape[dim + 1:]
    suffix = 1
    for size in shape[dim + 1:]:
        suffix *= int(size)
    out_total = 1
    for size in out_shape:
        out_total *= int(size)
    if out_total < 4096 or suffix == 0:
        return None
    if n == 2 and out_total < 1024 * 1024:
        return None

    flat = x.reshape([-1])
    write_lines = "\n".join(
        f"            @out{i}(oid) = @in0(base_in + {i} * suffix);"
        for i in range(n)
    )
    cuda_header, cuda_src = _unbind_cuda_source(n, suffix, write_lines)
    cpu_src = cpu_source(suffix, n, write_lines) if cpu_source is not None else ""
    outs = jt.code(
        [[out_total] for _ in range(n)],
        [x.dtype for _ in range(n)],
        [flat],
        cuda_header=cuda_header,
        cuda_src=cuda_src,
        cpu_src=cpu_src,
    )
    return _stop_grad_outputs([out.reshape(out_shape) for out in outs])


def _unique_code_cuda(*args, **kwargs):
    with jt.flag_scope(compile_options={"FLAGS:  --extended-lambda ": 1}):
        return jt.code(*args, **kwargs)


def _scan_2d_cuda(x, reverse):
    operations = get_library_ops("cub", load=True)
    if operations is None:
        raise RuntimeError("CUB is unavailable for CUDA cumsum")
    # float16/bfloat16 scan through a float32 buffer and come back narrow.
    # `cub_cumsum_op.cc` instantiates `cub::BlockScan<Tx, BLOCK_THREADS>` and
    # `DeviceScan::InclusiveSum` at the *element* type, so a half input is
    # accumulated in half: every partial is rounded, and a scan keeps every
    # partial, so the error grows along the axis. `jt.cumsum` over 4096 ones
    # answered 4092 in float16 and 3968 in bfloat16 -- the running sum stops
    # moving once it passes 2048 (resp. 256), which is where adding one no
    # longer changes the value. torch runs the scan in `acc_type<T>`, which is
    # float for both half types, and answers 4096; on a random input it
    # measured 1.78e-3 from the float64 reference where this was 3.34e-2.
    #
    # Done here rather than in the kernel because the CUB block scan's
    # accumulator type is the same template parameter as its storage type;
    # separating them is a rewrite of the kernel, and the extra float32 buffer
    # buys the same answer. The CPU kernel (`jittor/ops/scan.py::_scan_2d_cpu`)
    # does carry a separate accumulator and needs no buffer.
    from jittor._core.dtypes import dtype_name as _dtype_name
    dtype = x.dtype
    if _dtype_name(dtype) in ("float16", "bfloat16"):
        return operations.cub_cumsum(x.float32(), reverse).cast(dtype)
    return operations.cub_cumsum(x, reverse)


def unique_sort_header():
    return ('''
        #undef out
        #include <thrust/extrema.h>
        #include <thrust/device_ptr.h>
        #include <thrust/execution_policy.h>
        #include <thrust/device_vector.h>
        #include <thrust/sequence.h>

        #include <thrust/sequence.h>
        #include <thrust/sort.h>
        #include <thrust/unique.h>

        #include <cub/cub.cuh>
        #include <core/executor.h>
        '''
    )



def unique_sort_source():
    return ('''
            @alias(input_flatten, in0)
            @alias(indice, out)
            int dimlen = indice_shape0, dimsize = input_flatten_shape1;

            if (dimsize == 1) {
                size_t raw_allocation, d_allocation, temp_storage_bytes = 0;
                void *d_temp_storage = NULL;
                // Two allocations, not one block carved by hand. The old
                // code put the sorted keys at `raw_ptr + dimlen` -- 4*dimlen
                // bytes in, which is 8-byte aligned only when dimlen is
                // even, so an int64 or float64 input of odd length handed
                // cub a misaligned buffer. Carving the other way round
                // misaligns the int32 iota for 1- and 2-byte keys. Let the
                // allocator align each.
                size_t keys_bytes = dimlen * sizeof(input_flatten_type);
                size_t iota_bytes = dimlen * sizeof(int32_t);
                input_flatten_type* keys_out = (input_flatten_type*)runtime_executor().allocator->alloc(keys_bytes, raw_allocation);
                size_t iota_allocation;
                int32_t* raw_ptr = (int32_t*)runtime_executor().allocator->alloc(iota_bytes, iota_allocation);

                thrust::device_ptr<int32_t> arange_ptr = thrust::device_pointer_cast(raw_ptr);
                thrust::sequence(arange_ptr, arange_ptr + dimlen);

                cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, input_flatten_p,
                                                keys_out, thrust::raw_pointer_cast(arange_ptr), indice_p, dimlen);
                d_temp_storage = runtime_executor().allocator->alloc(temp_storage_bytes, d_allocation);
                cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, input_flatten_p,
                                                keys_out, thrust::raw_pointer_cast(arange_ptr), indice_p, dimlen);

                runtime_executor().allocator->free(raw_ptr, iota_bytes, iota_allocation);
                runtime_executor().allocator->free(keys_out, keys_bytes, raw_allocation);
                runtime_executor().allocator->free(d_temp_storage, temp_storage_bytes, d_allocation);
            } else {
                thrust::device_ptr<input_flatten_type> input_ptr = thrust::device_pointer_cast(input_flatten_p);
                thrust::device_ptr<int32_t> indice_ptr = thrust::device_pointer_cast(indice_p);

                thrust::sequence(indice_ptr, indice_ptr + dimlen);
                thrust::sort(thrust::device, indice_ptr, indice_ptr + dimlen,
                    [=] __device__ (int32_t a, int32_t b)->bool {
                        for(int i = 0; i < dimsize; ++i) {
                            input_flatten_type lhs = input_ptr[i + a * dimsize],
                                            rhs = input_ptr[i + b * dimsize];
                            if (lhs != rhs) return lhs < rhs;
                        }
                        return false;
                    });
            }
        '''
    )



def unique_compact_header():
    return ('''
            #undef out

            #include <thrust/extrema.h>
            #include <thrust/device_ptr.h>
            #include <thrust/execution_policy.h>

            #include <thrust/sequence.h>
            #include <thrust/unique.h>
            #include <thrust/sort.h>

            #include <thrust/scan.h>
            #include <thrust/fill.h>
            #include <core/executor.h>

            @alias(input_sorted, in0)
            @alias(diff, in1)
            @alias(indice, in2)
            @alias(output, out0)
            @alias(inverse, out1)
        '''
    )



def unique_compact_source(need_inverse):
    return (f"bool return_inverse = {int(need_inverse)};" +
        '''
            int dimlen = input_sorted_shape0, dimsize = input_sorted_shape1;
            size_t raw_allocation;
            int32_t* raw_ptr = (int32_t*)runtime_executor().allocator->alloc(2 * dimlen * sizeof(int), raw_allocation);

            thrust::device_ptr<int32_t> diff_ptr = thrust::device_pointer_cast(diff_p),
                                        inverse_ptr = thrust::device_pointer_cast(inverse_p),
                                        array_ptr = thrust::device_pointer_cast(raw_ptr),
                                        sum_ptr = thrust::device_pointer_cast(raw_ptr + dimlen),
                                        indice_ptr = thrust::device_pointer_cast(indice_p);
            thrust::device_ptr<input_sorted_type> input_ptr = thrust::device_pointer_cast(input_sorted_p);

            // diff has dimlen - 1 entries: diff[i] is whether row i + 1 starts
            // a new value. Row 0 is value 0.
            if (return_inverse && dimlen) {
                thrust::fill_n(sum_ptr, 1, 0);
                thrust::inclusive_scan(diff_ptr, diff_ptr + dimlen - 1, sum_ptr + 1);
                thrust::scatter(sum_ptr, sum_ptr + dimlen, indice_ptr, inverse_ptr);
            }

            thrust::sequence(array_ptr, array_ptr + dimlen);
            int32_t num = thrust::unique(array_ptr, array_ptr + dimlen,
                [=] __device__ (int32_t a, int32_t b)->bool {
                    for(int i = 0; i < dimsize; ++i) {
                        input_sorted_type lhs = input_ptr[i + a * dimsize],
                                        rhs = input_ptr[i + b * dimsize];
                        if (lhs != rhs) return false;
                    }
                    return true;
                }) - array_ptr;

            cudaMemcpy(output_p, raw_ptr, sizeof(int32_t) * num, cudaMemcpyDeviceToDevice);
            runtime_executor().allocator->free(raw_ptr, 2 * dimlen * sizeof(int32_t), raw_allocation);
            output->set_shape({ num });
        '''
    )



_SCATTER_ADD_DIM0_HEADER = r'''
__global__ static void scatter_init_copy_f32(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
}

template <typename IdxT>
__global__ static void scatter_add_rows_f32(
        float* __restrict__ out,
        const IdxT* __restrict__ idx,
        const float* __restrict__ src,
        int64_t E, int64_t N, int64_t C) {
    int64_t total = E * C;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (; i < total; i += stride) {
        int64_t row = (C == 1) ? i : (i / C);
        int64_t col = (C == 1) ? 0 : (i - row * C);
        int64_t dst = static_cast<int64_t>(idx[row]);
        if (dst >= 0 && dst < N) {
            atomicAdd(out + dst * C + col, src[i]);
        }
    }
}
'''

_SCATTER_ADD_DIM0_SOURCE = r'''
int64_t n_out = out0->num;
if (n_out > 0) {
    int blocks = (int)std::min<int64_t>((n_out + 255) / 256, 65535);
    scatter_init_copy_f32<<<blocks, 256>>>(out0_p, in0_p, n_out);
}
int64_t E = in1->shape[0];
int64_t N = out0->shape[0];
int64_t C = out0->shape.size() > 1 ? out0->shape[1] : 1;
int64_t total = E * C;
if (total > 0 && N > 0) {
    int blocks = (int)std::min<int64_t>((total + 255) / 256, 65535);
    scatter_add_rows_f32<<<blocks, 256>>>(out0_p, in1_p, in2_p, E, N, C);
}
'''


def _extract_row_index_1d(index):
    if index.ndim == 1:
        return index
    if index.ndim != 2:
        return None
    if index._producer_name() == "broadcast_to":
        base = index._input(0)
        if base.ndim == 2 and int(base.shape[0]) == int(index.shape[0]) and int(base.shape[1]) == 1:
            return base.reshape((-1,))
    if index._is_view():
        strides = tuple(index._storage_strides())
        if len(strides) == 2 and strides[1] == 0:
            return index[:, 0]
    return None


def _supports_scatter_add_dim0(x, dim, index, src, reduce="void"):
    if reduce != "add" or dim != 0:
        return False
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var) and isinstance(src, jt.Var)):
        return False
    if _output_requires_grad(x, src):
        return False
    if _jittor_dtype_name(x.dtype) != "float32" or _jittor_dtype_name(src.dtype) != "float32":
        return False
    if _jittor_dtype_name(index.dtype) not in ("int32", "int64"):
        return False
    if x.ndim not in (1, 2) or index.ndim != x.ndim or src.ndim != x.ndim:
        return False
    if tuple(int(s) for s in src.shape) != tuple(int(s) for s in index.shape):
        return False
    if x.ndim == 2 and int(index.shape[1]) != int(x.shape[1]):
        return False
    return _extract_row_index_1d(index) is not None


@optional_kernel("tensor.scatter", _CUDA_CODE_BACKENDS, supports=_supports_scatter_add_dim0)
def _scatter_add_dim0_cuda(x, dim, index, src, reduce="void"):
    idx_1d = _extract_row_index_1d(index)
    out = jt.code(
        x.shape, x.dtype, [x, idx_1d, src],
        cuda_header=_SCATTER_ADD_DIM0_HEADER,
        cuda_src=_SCATTER_ADD_DIM0_SOURCE,
    )
    return _stop_grad_outputs(out)


_SCAN_STRIDED_HEADER = r"""
#include <type/fp16_compute.h>

template <typename T, typename AccT, int REVERSE>
__global__ void _jt_cumsum_strided_k(
    const T* __restrict__ xp,
    T* __restrict__ yp,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t total_fibers = outer * inner;
    for (int64_t f = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += (int64_t)gridDim.x * blockDim.x) {
        const int64_t o = f / inner;
        const int64_t in_i = f - o * inner;
        const int64_t base = o * dim_size * inner + in_i;
        AccT acc = (AccT)0;
        if (REVERSE) {
            for (int64_t k = dim_size - 1; k >= 0; --k) {
                acc = acc + (AccT)xp[base + k * inner];
                yp[base + k * inner] = (T)acc;
            }
        } else {
            for (int64_t k = 0; k < dim_size; ++k) {
                acc = acc + (AccT)xp[base + k * inner];
                yp[base + k * inner] = (T)acc;
            }
        }
    }
}

template <typename T, typename AccT, int EXCLUSIVE>
__global__ void _jt_cumprod_warp_k(
    const T* __restrict__ xp,
    T* __restrict__ yp,
    int64_t rows, int64_t width
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t total_warps = (int64_t)gridDim.x * warps_per_block;
    for (int64_t row = (int64_t)blockIdx.x * warps_per_block + warp_in_block;
         row < rows;
         row += total_warps) {
        const int64_t row_start = row * width;
        AccT carry = (AccT)1;
        for (int64_t tile = 0; tile < width; tile += 32) {
            const int64_t col = tile + lane;
            const bool active = col < width;
            AccT v = active ? (AccT)xp[row_start + col] : (AccT)1;
            #pragma unroll
            for (int delta = 1; delta < 32; delta <<= 1) {
                AccT n = __shfl_up_sync(0xffffffffu, v, delta);
                if (lane >= delta) v = v * n;
            }
            AccT prev = __shfl_up_sync(0xffffffffu, v, 1);
            if (lane == 0) prev = (AccT)1;
            AccT v_incl = v * carry;
            AccT out_v = EXCLUSIVE ? (prev * carry) : v_incl;
            if (active) yp[row_start + col] = (T)out_v;
            carry = __shfl_sync(0xffffffffu, v_incl, 31);
        }
    }
}

template <typename T, typename AccT, int EXCLUSIVE>
__global__ void _jt_cumprod_strided_k(
    const T* __restrict__ xp,
    T* __restrict__ yp,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t total_fibers = outer * inner;
    for (int64_t f = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += (int64_t)gridDim.x * blockDim.x) {
        const int64_t o = f / inner;
        const int64_t in_i = f - o * inner;
        const int64_t base = o * dim_size * inner + in_i;
        AccT acc = (AccT)1;
        for (int64_t k = 0; k < dim_size; ++k) {
            const int64_t idx = base + k * inner;
            if (EXCLUSIVE) {
                yp[idx] = (T)acc;
                if (k + 1 < dim_size) {
                    acc = acc * (AccT)xp[idx];
                }
            } else {
                acc = acc * (AccT)xp[idx];
                yp[idx] = (T)acc;
            }
        }
    }
}

template <int EXCLUSIVE>
__global__ void _jt_cumprod_strided_vec4_k(
    const float4* __restrict__ xp,
    float4* __restrict__ yp,
    int64_t outer, int64_t dim_size, int64_t inner4
) {
    const int64_t total_fibers = outer * inner4;
    for (int64_t f = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += (int64_t)gridDim.x * blockDim.x) {
        const int64_t o = f / inner4;
        const int64_t in_i = f - o * inner4;
        const int64_t base = o * dim_size * inner4 + in_i;
        float4 acc = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        for (int64_t k = 0; k < dim_size; ++k) {
            const int64_t idx = base + k * inner4;
            if (EXCLUSIVE) {
                yp[idx] = acc;
                if (k + 1 < dim_size) {
                    float4 xv = xp[idx];
                    acc.x *= xv.x;
                    acc.y *= xv.y;
                    acc.z *= xv.z;
                    acc.w *= xv.w;
                }
            } else {
                float4 xv = xp[idx];
                acc.x *= xv.x;
                acc.y *= xv.y;
                acc.z *= xv.z;
                acc.w *= xv.w;
                yp[idx] = acc;
            }
        }
    }
}

// Exact, division-free, zero-safe O(D) cumprod backward recurrence:
//   Inclusive: S_{D-1} = g_{D-1}, S_i = g_i + x_{i+1} * S_{i+1},
//              dx_i = y_{i-1} * S_i  (y_{-1} = 1).
//   Exclusive: dx_{D-1} = 0; for i < D-1, S_i = g_{i+1} + x_{i+1} * S_{i+1}
//              (S_{D-1} = 0), dx_i = y_i * S_i  (y_i = prod_{j<i} x_j).
template <typename T, typename AccT, int EXCLUSIVE>
__global__ void _jt_cumprod_bwd_warp_k(
    const T* __restrict__ xp,
    const T* __restrict__ yp,
    const T* __restrict__ gp,
    T* __restrict__ dxp,
    int64_t rows, int64_t width
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t total_warps = (int64_t)gridDim.x * warps_per_block;
    const int64_t num_tiles = (width + 31) >> 5;
    for (int64_t row = (int64_t)blockIdx.x * warps_per_block + warp_in_block;
         row < rows;
         row += total_warps) {
        const int64_t row_start = row * width;
        AccT carry_s = (AccT)0;
        for (int64_t t = num_tiles - 1; t >= 0; --t) {
            const int64_t col = (t << 5) + lane;
            const bool active = col < width;
            AccT a = (AccT)0;
            AccT m = (AccT)1;
            if (EXCLUSIVE) {
                if (active) {
                    if (col == width - 1) {
                        a = (AccT)0;
                        m = (AccT)0;
                    } else if (col == width - 2) {
                        a = (AccT)gp[row_start + col + 1];
                        m = (AccT)0;
                    } else {
                        a = (AccT)gp[row_start + col + 1];
                        m = (AccT)xp[row_start + col + 1];
                    }
                }
            } else {
                if (active) {
                    a = (AccT)gp[row_start + col];
                    m = (col + 1 < width) ? (AccT)xp[row_start + col + 1] : (AccT)0;
                }
            }
            #pragma unroll
            for (int delta = 1; delta < 32; delta <<= 1) {
                AccT a_hi = __shfl_down_sync(0xffffffffu, a, delta);
                AccT m_hi = __shfl_down_sync(0xffffffffu, m, delta);
                if (lane + delta < 32) {
                    a = a + m * a_hi;
                    m = m * m_hi;
                }
            }
            AccT s = a + m * carry_s;
            if (active) {
                if (EXCLUSIVE) {
                    dxp[row_start + col] = (col == width - 1)
                        ? (T)0
                        : (T)((AccT)yp[row_start + col] * s);
                } else {
                    AccT excl = (col == 0) ? (AccT)1 : (AccT)yp[row_start + col - 1];
                    dxp[row_start + col] = (T)(excl * s);
                }
            }
            carry_s = __shfl_sync(0xffffffffu, s, 0);
        }
    }
}

template <typename T, typename AccT, int EXCLUSIVE>
__global__ void _jt_cumprod_bwd_k(
    const T* __restrict__ xp,
    const T* __restrict__ yp,
    const T* __restrict__ gp,
    T* __restrict__ dxp,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t total_fibers = outer * inner;
    for (int64_t f = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += (int64_t)gridDim.x * blockDim.x) {
        const int64_t o = f / inner;
        const int64_t in_i = f - o * inner;
        const int64_t base = o * dim_size * inner + in_i;
        AccT suffix = (AccT)0;
        if (EXCLUSIVE) {
            for (int64_t k = dim_size - 1; k >= 0; --k) {
                const int64_t idx = base + k * inner;
                if (k == dim_size - 1) {
                    dxp[idx] = (T)0;
                } else {
                    AccT g_next = (AccT)gp[idx + inner];
                    if (k == dim_size - 2) {
                        suffix = g_next;
                    } else {
                        suffix = g_next + (AccT)xp[idx + inner] * suffix;
                    }
                    dxp[idx] = (T)((AccT)yp[idx] * suffix);
                }
            }
        } else {
            for (int64_t k = dim_size - 1; k >= 0; --k) {
                const int64_t idx = base + k * inner;
                AccT g = (AccT)gp[idx];
                if (k == dim_size - 1) {
                    suffix = g;
                } else {
                    suffix = g + (AccT)xp[idx + inner] * suffix;
                }
                AccT excl = (k == 0) ? (AccT)1 : (AccT)yp[idx - inner];
                dxp[idx] = (T)(excl * suffix);
            }
        }
    }
}

template <int EXCLUSIVE>
__global__ void _jt_cumprod_bwd_vec4_k(
    const float4* __restrict__ xp,
    const float4* __restrict__ yp,
    const float4* __restrict__ gp,
    float4* __restrict__ dxp,
    int64_t outer, int64_t dim_size, int64_t inner4
) {
    const int64_t total_fibers = outer * inner4;
    for (int64_t f = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += (int64_t)gridDim.x * blockDim.x) {
        const int64_t o = f / inner4;
        const int64_t in_i = f - o * inner4;
        const int64_t base = o * dim_size * inner4 + in_i;
        float4 suffix = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (EXCLUSIVE) {
            for (int64_t k = dim_size - 1; k >= 0; --k) {
                const int64_t idx = base + k * inner4;
                if (k == dim_size - 1) {
                    dxp[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
                    float4 gn = gp[idx + inner4];
                    if (k == dim_size - 2) {
                        suffix = gn;
                    } else {
                        float4 xn = xp[idx + inner4];
                        suffix.x = gn.x + xn.x * suffix.x;
                        suffix.y = gn.y + xn.y * suffix.y;
                        suffix.z = gn.z + xn.z * suffix.z;
                        suffix.w = gn.w + xn.w * suffix.w;
                    }
                    float4 yv = yp[idx];
                    dxp[idx] = make_float4(
                        yv.x * suffix.x, yv.y * suffix.y,
                        yv.z * suffix.z, yv.w * suffix.w);
                }
            }
        } else {
            for (int64_t k = dim_size - 1; k >= 0; --k) {
                const int64_t idx = base + k * inner4;
                float4 g = gp[idx];
                if (k == dim_size - 1) {
                    suffix = g;
                } else {
                    float4 xn = xp[idx + inner4];
                    suffix.x = g.x + xn.x * suffix.x;
                    suffix.y = g.y + xn.y * suffix.y;
                    suffix.z = g.z + xn.z * suffix.z;
                    suffix.w = g.w + xn.w * suffix.w;
                }
                float4 excl = (k == 0)
                    ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                    : yp[idx - inner4];
                dxp[idx] = make_float4(
                    excl.x * suffix.x, excl.y * suffix.y,
                    excl.z * suffix.z, excl.w * suffix.w);
            }
        }
    }
}
"""


@lru_cache(maxsize=32)
def _cumsum_strided_kernel(dname, reverse):
    if dname in ("float16", "bfloat16"):
        acc_t = "float"
    elif dname == "int32":
        acc_t = "uint32_t"
    elif dname == "int64":
        acc_t = "uint64_t"
    else:
        acc_t = "in0_type"
    rev_flag = 1 if reverse else 0
    return jt.compile_code(
        cuda_header=_SCAN_STRIDED_HEADER,
        cuda_src=f'''
        const int64_t outer = (int64_t)s_outer;
        const int64_t dim_size = (int64_t)s_dim_size;
        const int64_t inner = (int64_t)s_inner;
        const int64_t total_fibers = outer * inner;
        if (total_fibers > 0 && dim_size > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total_fibers + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_cumsum_strided_k<in0_type, {acc_t}, {rev_flag}><<<blocks, threads>>>(
                in0_p, out0_p, outer, dim_size, inner);
            CHECK(0 == cudaGetLastError());
        }}
        ''',
        scalar_names=("s_outer", "s_dim_size", "s_inner"),
    )


def _cumsum_strided_cuda_code(x, outer, dim_size, inner, reverse):
    dname = _jittor_dtype_name(x.dtype)
    xc = x if x._storage_is_contiguous() else x.contiguous()
    kernel = _cumsum_strided_kernel(dname, bool(reverse))
    return kernel(xc.shape, xc.dtype, [xc], scalars=(outer, dim_size, inner))


class _CumsumStridedCuda(jt.Function):
    def __init__(self, outer, dim_size, inner, reverse=False):
        self.outer = outer
        self.dim_size = dim_size
        self.inner = inner
        self.reverse = reverse

    def execute(self, x):
        return _cumsum_strided_cuda_code(
            x, self.outer, self.dim_size, self.inner, self.reverse
        )

    def grad(self, g):
        if g is None:
            return None
        from jittor._core.var import device_scope_like
        with device_scope_like(g):
            return _CumsumStridedCuda(
                self.outer, self.dim_size, self.inner, not self.reverse
            )(g)


def _cumsum_cuda_fast(x, dim):
    if x.dtype.is_complex() or x.numel() == 0 or x.ndim <= 1:
        return None
    if dim == x.ndim - 1:
        return None
    outer = 1
    for s in x.shape[:dim]:
        outer *= int(s)
    dim_size = int(x.shape[dim])
    inner = 1
    for s in x.shape[dim + 1:]:
        inner *= int(s)
    if inner <= 1 or dim_size > 2048 or outer * inner < 32:
        return None
    if not _output_requires_grad(x):
        from jittor._core.var import device_scope_like
        with device_scope_like(x):
            y = _cumsum_strided_cuda_code(x, outer, dim_size, inner, False)
            return _stop_grad_outputs(y)
    from jittor._core.var import device_scope_like
    with device_scope_like(x):
        return _CumsumStridedCuda(outer, dim_size, inner, False)(x)


_CUMPROD_PENDING = {}


def _record_pending_cumprod(y, x, dim, outer, dim_size, inner, dname, cp_needs_grad):
    if dim_size < 2 or getattr(x, "_jittor_torch_force_cpu", False):
        return
    yid = y.id
    x_ref = weakref.ref(x)
    weakref.finalize(y, _CUMPROD_PENDING.pop, yid, None)
    x_ver = tuple(x._saved_storage_version())
    cp_in_ver = None
    if not cp_needs_grad and y._producer_op() == "code":
        y_ins = y._inputs()
        if len(y_ins) == 1:
            cp_in_ver = tuple(y_ins[0]._saved_storage_version())
    _CUMPROD_PENDING[yid] = (
        x_ref, x_ver, cp_in_ver, int(dim), int(outer), int(dim_size), int(inner),
        dname, bool(cp_needs_grad),
    )


@lru_cache(maxsize=32)
def _cumprod_fwd_kernel(dname, exclusive):
    if dname in ("float16", "bfloat16"):
        acc_t = "float"
    elif dname == "int32":
        acc_t = "uint32_t"
    elif dname == "int64":
        acc_t = "uint64_t"
    else:
        acc_t = "in0_type"
    excl_flag = 1 if exclusive else 0
    vec4_branch = ""
    if dname == "float32":
        vec4_branch = f'''else if ((inner & 3) == 0 && ((((uintptr_t)in0_p | (uintptr_t)out0_p) & 15) == 0)) {{
                constexpr int threads = 256;
                const int64_t inner4 = inner >> 2;
                const int64_t total_fibers4 = outer * inner4;
                const int64_t raw_blocks = (total_fibers4 + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_cumprod_strided_vec4_k<{excl_flag}><<<blocks, threads>>>(
                    reinterpret_cast<const float4*>(in0_p),
                    reinterpret_cast<float4*>(out0_p),
                    outer, dim_size, inner4);
            }} '''
    return jt.compile_code(
        cuda_header=_SCAN_STRIDED_HEADER,
        cuda_src=f'''
        const int64_t outer = (int64_t)s_outer;
        const int64_t dim_size = (int64_t)s_dim_size;
        const int64_t inner = (int64_t)s_inner;
        const int64_t total_fibers = outer * inner;
        if (total_fibers > 0 && dim_size > 0) {{
            if (inner == 1 && dim_size <= 256) {{
                const int64_t raw_blocks = (outer + 7) / 8;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_cumprod_warp_k<in0_type, {acc_t}, {excl_flag}><<<blocks, 256>>>(
                    in0_p, out0_p, outer, dim_size);
            }} {vec4_branch}else {{
                constexpr int threads = 256;
                const int64_t raw_blocks = (total_fibers + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_cumprod_strided_k<in0_type, {acc_t}, {excl_flag}><<<blocks, threads>>>(
                    in0_p, out0_p, outer, dim_size, inner);
            }}
            CHECK(0 == cudaGetLastError());
        }}
        ''',
        scalar_names=("s_outer", "s_dim_size", "s_inner"),
    )


def _cumprod_fwd_cuda_code(x, outer, dim_size, inner, exclusive=False):
    dname = _jittor_dtype_name(x.dtype)
    xc = x if x._storage_is_contiguous() else x.contiguous()
    kernel = _cumprod_fwd_kernel(dname, bool(exclusive))
    return kernel(xc.shape, xc.dtype, [xc], scalars=(outer, dim_size, inner))


@lru_cache(maxsize=32)
def _cumprod_bwd_kernel(dname, exclusive):
    acc_t = "float" if dname in ("float16", "bfloat16") else "in0_type"
    excl_flag = 1 if exclusive else 0
    vec4_branch = ""
    if dname == "float32":
        vec4_branch = f'''else if ((inner & 3) == 0 && ((((uintptr_t)in0_p | (uintptr_t)in1_p | (uintptr_t)in2_p | (uintptr_t)out0_p) & 15) == 0)) {{
                constexpr int threads = 256;
                const int64_t inner4 = inner >> 2;
                const int64_t total_fibers4 = outer * inner4;
                const int64_t raw_blocks = (total_fibers4 + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_cumprod_bwd_vec4_k<{excl_flag}><<<blocks, threads>>>(
                    reinterpret_cast<const float4*>(in0_p),
                    reinterpret_cast<const float4*>(in1_p),
                    reinterpret_cast<const float4*>(in2_p),
                    reinterpret_cast<float4*>(out0_p),
                    outer, dim_size, inner4);
            }} '''
    return jt.compile_code(
        cuda_header=_SCAN_STRIDED_HEADER,
        cuda_src=f'''
        const int64_t outer = (int64_t)s_outer;
        const int64_t dim_size = (int64_t)s_dim_size;
        const int64_t inner = (int64_t)s_inner;
        const int64_t total_fibers = outer * inner;
        if (total_fibers > 0 && dim_size > 0) {{
            if (inner == 1 && dim_size <= 256) {{
                const int64_t raw_blocks = (outer + 7) / 8;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_cumprod_bwd_warp_k<in0_type, {acc_t}, {excl_flag}><<<blocks, 256>>>(
                    in0_p, in1_p, in2_p, out0_p, outer, dim_size);
            }} {vec4_branch}else {{
                constexpr int threads = 256;
                const int64_t raw_blocks = (total_fibers + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_cumprod_bwd_k<in0_type, {acc_t}, {excl_flag}><<<blocks, threads>>>(
                    in0_p, in1_p, in2_p, out0_p, outer, dim_size, inner);
            }}
            CHECK(0 == cudaGetLastError());
        }}
        ''',
        scalar_names=("s_outer", "s_dim_size", "s_inner"),
    )


def _cumprod_bwd_cuda_code(x, y, dout, outer, dim_size, inner, exclusive=False):
    dname = _jittor_dtype_name(x.dtype)
    xc = x if x._storage_is_contiguous() else x.contiguous()
    yc = y if y._storage_is_contiguous() else y.contiguous()
    gc = dout if dout._storage_is_contiguous() else dout.contiguous()
    kernel = _cumprod_bwd_kernel(dname, bool(exclusive))
    return kernel(xc.shape, xc.dtype, [xc, yc, gc], scalars=(outer, dim_size, inner))


class _CumprodCuda(jt.Function):
    def __init__(self, outer, dim_size, inner, exclusive=False):
        self.outer = outer
        self.dim_size = dim_size
        self.inner = inner
        self.exclusive = bool(exclusive)

    def execute(self, x):
        xc = x if x._storage_is_contiguous() else x.contiguous()
        y = _cumprod_fwd_cuda_code(xc, self.outer, self.dim_size, self.inner, self.exclusive)
        self.saved = (xc, y)
        return y

    def grad(self, g):
        if g is None:
            return None
        from jittor._core.var import device_scope_like
        xc, y = self.saved
        with device_scope_like(g):
            return _cumprod_bwd_cuda_code(
                xc, y, g, self.outer, self.dim_size, self.inner, self.exclusive
            )


def _cumprod_cuda_fast(x, dim):
    dname = _jittor_dtype_name(x.dtype)
    if dname not in ("float32", "float64", "float16", "bfloat16", "int32", "int64"):
        return None
    if x.numel() == 0:
        return None
    if x.ndim == 0:
        return x.clone()
    if dim < 0:
        dim += x.ndim
    outer = 1
    for s in x.shape[:dim]:
        outer *= int(s)
    dim_size = int(x.shape[dim])
    inner = 1
    for s in x.shape[dim + 1:]:
        inner *= int(s)
    cp_needs_grad = _output_requires_grad(x)
    if dim_size > 4096:
        return None
    from jittor._core.var import device_scope_like
    if not cp_needs_grad:
        with device_scope_like(x):
            y = _cumprod_fwd_cuda_code(x, outer, dim_size, inner, exclusive=False)
            y = _stop_grad_outputs(y)
    else:
        with device_scope_like(x):
            y = _CumprodCuda(outer, dim_size, inner, exclusive=False)(x)
    _record_pending_cumprod(y, x, dim, outer, dim_size, inner, dname, cp_needs_grad)
    return y


def _is_const_ones_var(v):
    if not isinstance(v, jt.Var) or not v.is_stop_grad() or v.is_finished:
        return False
    reader = getattr(jt.core, "_pending_host_scalar", None)
    if reader is not None:
        return reader(v) == 1.0
    return False


def _cat_exclusive_cumprod_cuda(a, b, dim):
    """Fuse ``torch.cat((ones, torch.cumprod(x, dim)[:, :-1, ...]), dim)`` into one exclusive cumprod."""
    if not _CUMPROD_PENDING:
        return None
    if not (isinstance(a, jt.Var) and isinstance(b, jt.Var)):
        return None
    if getattr(a, "_jittor_torch_force_cpu", False) or getattr(b, "_jittor_torch_force_cpu", False):
        return None
    if a.ndim != b.ndim or a.ndim == 0 or a.dtype != b.dtype:
        return None
    d = dim + a.ndim if dim < 0 else dim
    if d < 0 or d >= a.ndim or int(a.shape[d]) != 1:
        return None
    cur = b
    if cur._producer_op() == "clone":
        ins = cur._inputs()
        if len(ins) != 1:
            return None
        cur = ins[0]
    if cur._producer_op() != "getitem":
        return None
    ins = cur._inputs()
    if len(ins) != 1:
        return None
    cp = ins[0]
    entry = _CUMPROD_PENDING.get(cp.id)
    if entry is None:
        return None
    x_ref, x_ver, cp_in_ver, cp_dim, outer, dim_size, inner, dname, cp_needs_grad = entry
    if cp_dim != d or int(b.shape[d]) != dim_size - 1:
        return None
    x_live = x_ref()
    if x_live is not None:
        if tuple(x_live._saved_storage_version()) != x_ver:
            return None
        if cp_needs_grad and not x_live.requires_grad:
            return None
    if not cp_needs_grad:
        x = None
        if cp_in_ver is not None and cp._producer_op() == "code":
            cp_ins = cp._inputs()
            if len(cp_ins) == 1 and tuple(cp_ins[0]._saved_storage_version()) == cp_in_ver:
                x = cp_ins[0]
        if x is None:
            x = x_live
    else:
        x = x_live
    if x is None or getattr(x, "_jittor_torch_force_cpu", False):
        return None
    if x.dtype != b.dtype or _jittor_dtype_name(x.dtype) != dname:
        return None
    expected_shape = tuple(int(s) for s in cp.shape)
    if tuple(int(s) for s in x.shape) != expected_shape:
        return None
    if any(int(a.shape[i]) != expected_shape[i] or int(b.shape[i]) != expected_shape[i]
           for i in range(a.ndim) if i != d):
        return None
    # Verify `b` / `cur` is strictly the contiguous prefix slice `[..., :dim_size-1, ...]` along `d`
    # (rejects suffix slices `1:`, negative-step reversals, and strided slices `::2`).
    # When `b` is a `clone` wrapper around a stopped `getitem`, physical-view metadata lives on `b`.
    view = b if b._storage_view_is_physical() else cur
    cp_strides = tuple(int(s) for s in cp._storage_strides())
    if (not view._storage_view_is_physical()
            or int(view._storage_offset()) != 0
            or int(cur._storage_offset()) != 0
            or tuple(int(s) for s in view._storage_strides()) != cp_strides
            or tuple(int(s) for s in cur._storage_strides()) != cp_strides):
        return None
    if not _is_const_ones_var(a):
        return None
    from jittor._core.var import device_scope_like
    if not cp_needs_grad or not _output_requires_grad(x):
        with device_scope_like(x):
            out = _cumprod_fwd_cuda_code(x, outer, dim_size, inner, exclusive=True)
            return _stop_grad_outputs(out)
    with device_scope_like(x):
        return _CumprodCuda(outer, dim_size, inner, exclusive=True)(x)


for _backend in _CUDA_CODE_BACKENDS:
    register_kernel("misc.unique_code", _backend, _unique_code_cuda)
    register_kernel("misc.scan_2d", _backend, _scan_2d_cuda)
    register_kernel("tensor.cumsum", _backend, _cumsum_cuda_fast)
    register_kernel("tensor.cumprod", _backend, _cumprod_cuda_fast)
    register_kernel("tensor.cat_exclusive_cumprod", _backend, _cat_exclusive_cumprod_cuda)
del _backend
