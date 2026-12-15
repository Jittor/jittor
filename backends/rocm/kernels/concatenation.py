"""Bounded, dense multi-input copies for native ROCm cat and stack.

The ordinary differentiable concat graph remains the owner of unsupported
layouts, promoted dtypes, empty/dynamic dimensions and autograd. This provider
only removes the temporary destination and the chain of slice-write operators
from a gradient-free, same-dtype join.
"""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


# Plain scalar storage types: the copy must preserve bits, not perform math.
DTYPES = frozenset(('bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32',
                    'int64', 'uint64', 'float16', 'bfloat16', 'float32', 'float64'))
_MAX_NUMEL = 2147483647
_MAX_INPUTS = 32
_MEAN_MIN_ELEMENTS = 1 << 15
_MEAN_TILE = 2048
_MEAN_MAX_BLOCKS = 1024


def _geometry(xs, dim, stack=False, *, channels_last=False):
    if (not isinstance(xs, (list, tuple)) or not 2 <= len(xs) <= _MAX_INPUTS
            or type(dim) is not int or not all(isinstance(x, jt.Var) for x in xs)
            or _output_requires_grad(xs)):
        return None
    # concat itself enables keep_reduce during selection; no other AMP policy
    # is admitted, since those can promote the result rather than just copy it.
    if jt.flags.amp_reg & ~jt.amp_flags.keep_reduce:
        return None
    first = xs[0]
    shape = tuple(first.shape)
    rank = len(shape)
    if not rank:
        return None  # preserve scalar stack and invalid scalar cat semantics
    ndim = rank + int(stack)
    dim = dim + ndim if dim < 0 else dim
    if not 0 <= dim < ndim:
        return None
    dtype = dtype_name(first.dtype)
    if dtype not in DTYPES:
        return None
    if channels_last and (stack or rank != 4 or dim != 1
                          or dtype not in ('float16', 'bfloat16')):
        return None
    total = 0
    extent = 0
    for x in xs:
        # Check layout before materializing the shape of a strided input.
        # Slicing followed by concatenation often takes the generic path.
        if ((not _dense_channels_last(x) if channels_last else not x._storage_is_contiguous())
                or getattr(x, '_jittor_torch_force_cpu', False)):
            return None
        dims = shape if x is first else tuple(x.shape)
        if len(dims) != rank or min(dims) <= 0:
            return None
        if x is not first and dtype_name(x.dtype) != dtype:
            return None
        if stack:
            if dims != shape:
                return None
        elif dims[:dim] != shape[:dim] or dims[dim+1:] != shape[dim+1:]:
            return None
        size = x.numel()
        if not 0 < size <= _MAX_NUMEL - total:
            return None
        total += size
        if not stack:
            extent += dims[dim]
    # The selector has already checked all tensor placements. Recheck here
    # because the shared stack provider can also be invoked by the ordinary
    # stack wrapper. Do not change the caller's device to make a copy eligible.
    backend, device = jt.core.dispatch_context(xs)
    if (backend != 'rocm' or device != jt.current_device()
            or any(int(x.device_id) >= 0 and int(x.device_id) != device for x in xs)):
        return None
    # Preserve the generic allocation/placement owner for an explicitly
    # conflicting ambient placement, e.g. CPU values inside a GPU module.
    ambient = jt.core._current_tensor_placement()
    placement = int(first.placement_backend)
    if (placement >= 0 and ambient is not None and ambient[0] >= 0
            and ambient != (placement, max(int(first.device_id), 0))):
        return None
    if channels_last and (total < _CL_MIN_ELEMENTS or shape[0] > 65535
                            or sum((int(x.shape[1]) + 31) // 32 for x in xs) > 65535):
        return None
    if stack:
        output = shape[:dim] + (len(xs),) + shape[dim:]
    else:
        output = shape[:dim] + (extent,) + shape[dim+1:]
    return rank, dim, output


_CL_MIN_ELEMENTS = 1 << 18


def _dense_channels_last(x):
    # Singleton extents do not contribute to physical offsets.
    if x.ndim != 4 or x._storage_offset():
        return False
    expected = 1
    strides = x._storage_strides()
    for axis in (1, 3, 2, 0):
        length = x.shape[axis]
        if length <= 0 or (length > 1 and strides[axis] != expected):
            return False
        expected *= length
    return True


def supported(xs, dim):
    return (_geometry(xs, dim) is not None
            or _geometry(xs, dim, channels_last=True) is not None)


@lru_cache(maxsize=128)
def _source(count, rank, axis):
    # Cache by rank/axis/count, not by the actual extents (or any allocation
    # address). Read every width from the live CodeOp operands on each run.
    pointers = ', '.join(f'in{i}_p' for i in range(count))
    widths = '\n'.join(
        f'    for (int d = {axis}; d < {rank}; ++d) args.width[{i}] *= in{i}->shape[d];'
        for i in range(count))
    return r'''
    __global__ __launch_bounds__(256) static void hip_join_interleaved(
            HipJoinArgs<in0_type, %(count)d> args, out0_type* out,
            unsigned int count, unsigned int dst_width, unsigned int dst_recip,
            bool uniform) {
        // Short scalar slices: give neighboring lanes neighboring stores.
        const unsigned int step = gridDim.x * blockDim.x;
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
            const unsigned int row = hip_join_div(i, dst_width, dst_recip);
            const unsigned int col = i - row * dst_width;
            unsigned int input = 0;
            if (uniform) {
                input = hip_join_div(col, args.width[0], args.recip[0]);
            } else {
                unsigned int hi = %(count)d;
                while (input + 1 < hi) {
                    unsigned int mid = (input + hi) / 2;
                    if (args.prefix[mid] <= col) input = mid;
                    else hi = mid;
                }
            }
            out[i] = args.ptr[input][row * args.width[input] + col - args.prefix[input]];
        }
        return;
    }
    HipJoinArgs<in0_type, %(count)d> args{};
    const in0_type* pointers[%(count)d] = {%(pointers)s};
    for (int i = 0; i < %(count)d; ++i) {
        args.ptr[i] = pointers[i]; args.width[i] = 1;
    }
%(widths)s
    unsigned int rows = 1;
    for (int d = 0; d < %(axis)d; ++d) rows *= in0->shape[d];
    unsigned int dst_width = 0, max_width = 0;
    bool vectorized = reinterpret_cast<uintptr_t>(out0_p) %% 16 == 0;
    bool uniform = true;
    for (int i = 0; i < %(count)d; ++i) {
        uniform = uniform && args.width[i] == args.width[0];
        args.prefix[i] = dst_width;
        dst_width += args.width[i];
        max_width = std::max(max_width, args.width[i]);
        vectorized = vectorized && reinterpret_cast<uintptr_t>(args.ptr[i]) %% 16 == 0
            && args.width[i] %% (16 / sizeof(in0_type)) == 0;
    }
    const bool interleaved = !vectorized && rows > 1 && max_width <= (%(count)d == 2 ? 32 : 15);
    const unsigned int pack = vectorized ? 16 / sizeof(in0_type) : 1;
    if (interleaved) {
        const unsigned int bytes = max_width * sizeof(in0_type);
        uintptr_t align = reinterpret_cast<uintptr_t>(out0_p);
        for (auto* p : args.ptr) align |= reinterpret_cast<uintptr_t>(p);
        const unsigned int count = rows * %(count)d;
        const unsigned int blocks = std::min((count + 255) / 256, 65535u);
        // Each lane copies a complete short slice for uniform rows. Width
        // disappears from device indexing, leaving a compile-time divisor.
        if (uniform && bytes == 8 && (align & 7) == 0) {
            hip_join_uniform<<<blocks, 256>>>(args, reinterpret_cast<uint2*>(out0_p), count);
        } else if (uniform && bytes == 4 && (align & 3) == 0) {
            hip_join_uniform<<<blocks, 256>>>(args, reinterpret_cast<unsigned int*>(out0_p), count);
        } else if (uniform && max_width == 1) {
            hip_join_uniform<<<blocks, 256>>>(args, out0_p, count);
        } else {
            for (int i = 0; i < %(count)d; ++i) args.recip[i] = hip_join_recip(args.width[i]);
            const unsigned int work = rows * dst_width;
            hip_join_interleaved<<<std::min((work + 255) / 256, 65535u), 256>>>(
                args, out0_p, work, dst_width, hip_join_recip(dst_width), uniform);
        }
    } else {
        for (int i = 0; i < %(count)d; ++i) {
            args.width[i] /= pack;
            args.prefix[i] /= pack;
            args.recip[i] = hip_join_recip(args.width[i]);
        }
        const unsigned int work = rows * (max_width / pack);
        const unsigned int blocks = std::min((work + 255) / 256, 65535u);
        const dim3 grid(blocks, %(count)d);
        if (vectorized) {
            auto* dest = reinterpret_cast<uint4*>(out0_p);
            if (rows == 1) {
                hip_join_copy<uint4, true><<<grid, 256>>>(args, dest, rows, dst_width / pack);
            } else if (max_width / pack >= 64 && max_width / pack <= 3 * 64 && rows >= 64) {
                // Use one wave per row within a tile. Longer rows favor
                // the linear source walk, which traverses more of each row
                // before moving on to the next one.
                const dim3 tiles((max_width / pack + 63) / 64, %(count)d,
                                 std::min((rows + 3) / 4, 65535u));
                hip_join_tiled<<<tiles, 256>>>(args, dest, rows, dst_width / pack);
            } else {
                hip_join_copy<uint4, false><<<grid, 256>>>(args, dest, rows, dst_width / pack);
            }
        } else {
            if (rows == 1) hip_join_copy<out0_type, true><<<grid, 256>>>(args, out0_p, rows, dst_width);
            else hip_join_copy<out0_type, false><<<grid, 256>>>(args, out0_p, rows, dst_width);
        }
    }
    CHECK(hipGetLastError() == hipSuccess);
    ''' % dict(count=count, rank=rank, axis=axis, pointers=pointers, widths=widths)


# Shared by the Python owner and its guarded native frontend builder.
_JOIN_HEADER = r'''
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
namespace jittor {
// CodeOp moves leading __global__ definitions to namespace scope. A
// template header keeps this argument record there too, before the kernel.
template <typename T, int N> struct HipJoinArgs {
    const T* ptr[N];
    unsigned int width[N];
    unsigned int prefix[N];
    unsigned int recip[N];
};
inline unsigned int hip_join_recip(unsigned int divisor) {
    return divisor > 1 ? (uint64_t{1} << 32) / divisor : 0;
}
__device__ __forceinline__ unsigned int hip_join_div(unsigned int i, unsigned int divisor,
                                                      unsigned int recip) {
    // floor(2^32 / divisor) underestimates the quotient by at most one
    // for a 32-bit numerator. Correct it exactly without device division.
    const unsigned int q = __umulhi(i, recip);
    return divisor == 1 ? i : q + (i - q * divisor >= divisor);
}

template<class T, class Scalar, int N>
__global__ __launch_bounds__(256) static void hip_join_uniform(
        HipJoinArgs<Scalar, N> args, T* out, unsigned int count) {
    const unsigned int step = gridDim.x * blockDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
        const unsigned int row = i / N;
        const unsigned int input = i - row * N;
        out[i] = reinterpret_cast<const T*>(args.ptr[input])[row];
    }
    return;
}

template<class Scalar, int N>
__global__ __launch_bounds__(256) static void hip_join_tiled(
        HipJoinArgs<Scalar, N> args, uint4* out, unsigned int rows, unsigned int dst_width) {
    const unsigned int input = blockIdx.y;
    const unsigned int width = args.width[input];
    const unsigned int col = blockIdx.x * 64 + threadIdx.x % 64;
    if (col < width) {
        const auto* src = reinterpret_cast<const uint4*>(args.ptr[input]) + col;
        auto* dst = out + args.prefix[input] + col;
        for (unsigned int row = blockIdx.z * 4 + threadIdx.x / 64; row < rows; row += gridDim.z * 4)
            dst[row * dst_width] = src[row * width];
    }
    return;
}

template<class T, bool SingleRow, class Scalar, int N>
__global__ __launch_bounds__(256) static void hip_join_copy(
        HipJoinArgs<Scalar, N> args, T* out, unsigned int rows, unsigned int dst_width) {
    // One input per block. In the wide path, every lane copies a full
    // 16-byte pack. All widths and prefixes are already in packs.
    const unsigned int input = blockIdx.y;
    const unsigned int width = args.width[input], count = rows * width;
    const unsigned int stride_gap = dst_width - width;
    const auto* src = reinterpret_cast<const T*>(args.ptr[input]);
    auto* dst = out + args.prefix[input];
    const unsigned int step = gridDim.x * blockDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
        const unsigned int row = SingleRow ? 0 : hip_join_div(i, width, args.recip[input]);
        dst[i + row * stride_gap] = src[i];
    }
    return;
}
}
'''


def _copy(xs, geometry):
    rank, axis, output_shape = geometry
    result = _stop_grad_outputs(jt.code(output_shape, xs[0].dtype, list(xs),
        cuda_header=_JOIN_HEADER, cuda_src=_source(len(xs), rank, axis), backend='rocm'))
    if (dtype_name(result.dtype) == 'float32' and result.numel() >= _MEAN_MIN_ELEMENTS
            and all(not x._has_view_provenance() for x in xs)):
        # Integer metadata pins the exact producer output and input versions.
        # Never hold a mutable Python input object or a device pointer here.
        result._rocm_join_mean_provenance = (
            result.id, tuple((x.id, x._autograd_version()) for x in xs))
    return result


_CL_HEADER = r'''
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace jittor {
template <typename T, int N> struct CLJoinArgs {
    const T* ptr[N]; unsigned int channels[N]; unsigned int tiles[N];
};
}
'''


@lru_cache(maxsize=32)
def _channel_join_source(count):
    tile, rows = 32, 8
    pointers = ', '.join(f'in{i}_p' for i in range(count))
    channels = '\n'.join(f'    args.channels[{i}] = in{i}->shape[3];' for i in range(count))
    return r'''
__global__ __launch_bounds__(256) static void hip_channel_join(CLJoinArgs<in0_type, %(count)d> args, out0_type* out,
                                      unsigned int spatial, unsigned int channels) {
    constexpr unsigned int T = %(tile)d;
    constexpr unsigned int R = %(rows)d;
    __shared__ unsigned short data[T][T+1];
    unsigned int input = 0, first = 0, dst = 0;
    while (input + 1 < %(count)d && blockIdx.y >= first + args.tiles[input]) {
        first += args.tiles[input]; dst += args.channels[input]; ++input;
    }
    const unsigned int c = args.channels[input];
    const unsigned int a = (blockIdx.y-first)*T;
    const unsigned int b = blockIdx.x*T;
    const auto* inp = reinterpret_cast<const unsigned short*>(args.ptr[input]) + blockIdx.z*spatial*c;
    auto* outp = reinterpret_cast<unsigned short*>(out) + (blockIdx.z*channels+dst)*spatial;
    const unsigned int j = threadIdx.x%%T, k = threadIdx.x/T;
    #pragma unroll
    for (unsigned int t=0; t<T; t+=R) {
        if (a+j < c && b+k+t < spatial) data[k+t][j] = inp[(b+k+t)*c+a+j];
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int t=0; t<T; t+=R) {
        if (b+j < spatial && a+k+t < c) outp[(a+k+t)*spatial+b+j] = data[j][k+t];
    }
    return;
}
CLJoinArgs<in0_type, %(count)d> args{};
const in0_type* ptrs[%(count)d] = {%(pointers)s};
for (int i=0;i<%(count)d;++i) args.ptr[i]=ptrs[i];
%(channels)s
unsigned int tiles=0, channels=0;
for (int i=0;i<%(count)d;++i) {
    args.tiles[i]=(args.channels[i]+%(tile)d-1)/%(tile)d;
    tiles+=args.tiles[i]; channels+=args.channels[i];
}
unsigned int spatial=in0->shape[1]*in0->shape[2];
hip_channel_join<<<dim3((spatial+%(tile)d-1)/%(tile)d,tiles,in0->shape[0]),%(tile)d*%(rows)d>>>(args,out0_p,spatial,channels);
CHECK(hipGetLastError()==hipSuccess);
''' % dict(count=count,tile=tile,rows=rows,pointers = pointers,channels=channels)


def _channel_join(xs, geometry):
    _, _, shape = geometry
    # The physical NHWC view is dense; CodeOp may directly consume it.
    physical = [x.permute(0, 2, 3, 1) for x in xs]
    return _stop_grad_outputs(jt.code(shape, xs[0].dtype, physical,
        cuda_header=_CL_HEADER, cuda_src=_channel_join_source(len(xs)), backend='rocm'))


def concat(xs, dim):
    geometry = _geometry(xs, dim)
    if geometry is not None:
        return _copy(xs, geometry)
    geometry = _geometry(xs, dim, channels_last=True)
    if geometry is not None:
        return _channel_join(xs, geometry)
    return None


def _packed_view(x, pack):
    """Return dense storage and the packed view's relative element offset."""
    shape = tuple(x.shape)
    strides = tuple(x._storage_strides())
    if strides[-1] != 1 or any(s < 0 or s % pack for s in strides[:-1]):
        return None
    base = x
    seen = set()
    while not base._storage_is_contiguous():
        if base.id in seen:
            return None
        seen.add(base.id)
        base = base._storage_view_base_object()
        if not isinstance(base, jt.Var):
            return None
    offset = x._storage_offset() - base._storage_offset()
    if (base.dtype != x.dtype or base.placement_backend != x.placement_backend
            or base.device_id != x.device_id or offset < 0 or offset % pack
            or offset + sum((n - 1) * s for n, s in zip(shape, strides)) >= base.numel()):
        return None
    return base, strides, offset


@lru_cache(maxsize=128)
def _strided_source(shape, axis, split, layouts):
    def offset(strides, base, start):
        terms = [f'{base - start * strides[axis]}LL', 'column']
        span = 1
        for size, stride in zip(reversed(shape[:-1]), reversed(strides[:-1])):
            if size > 1 and stride:
                terms.append(f'(row / {span} % {size}) * {stride}LL')
            span *= size
        return ' + '.join(terms)

    inner = 1
    for extent in shape[axis+1:-1]:
        inner *= extent
    a = offset(*layouts[0], 0)
    b = offset(*layouts[1], split)
    return f'''
__global__ __launch_bounds__(256) static void hip_join_strided(const in0_type* a, const in1_type* b,
                                      out0_type* out, unsigned count) {{
    constexpr unsigned pack = 16 / sizeof(out0_type);
    constexpr unsigned row_packs = {shape[-1]} / pack;
    const unsigned step = blockDim.x * gridDim.x;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {{
        const unsigned row = i / row_packs, column = i % row_packs * pack;
        const bool left = row / {inner} % {shape[axis]} < {split};
        const auto* src = left ? a + ({a}) : b + ({b});
        auto* dst = out + i * pack;
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {{
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        }} else {{
            #pragma unroll
            for (unsigned j = 0; j < pack; ++j) dst[j] = src[j];
        }}
    }}
    return;
}}
const unsigned count = out0->num / (16 / sizeof(out0_type));
hip_join_strided<<<std::min((count + 255) / 256, 4096u), 256>>>(in0_p, in1_p, out0_p, count);
CHECK(hipGetLastError() == hipSuccess);
'''


def concat_strided_inference(xs, dim):
    if (not jt.flags.no_grad or jt.flags.amp_reg & ~jt.amp_flags.keep_reduce
            or len(xs) != 2 or not all(isinstance(x, jt.Var) for x in xs)
            or all(x._storage_is_contiguous() for x in xs)):
        return None
    a, b = xs
    shape, other = tuple(a.shape), tuple(b.shape)
    pack = {'float32': 4, 'float16': 8, 'bfloat16': 8}.get(dtype_name(a.dtype))
    if (pack is None or a.dtype != b.dtype or len(shape) != len(other)
            or not 0 <= dim < len(shape) - 1 or min(*shape, *other) <= 0
            or shape[:dim] != other[:dim] or shape[dim+1:] != other[dim+1:]
            or shape[-1] % pack or not (1 << 16 <= a.numel() + b.numel() <= 1 << 24)):
        return None
    layouts = [_packed_view(x, pack) for x in xs]
    if any(layout is None for layout in layouts):
        return None
    output = shape[:dim] + (shape[dim] + other[dim],) + shape[dim+1:]
    return _stop_grad_outputs(jt.code(output, a.dtype, [l[0] for l in layouts],
        cuda_header='#include <hip/hip_runtime.h>\n#include <algorithm>\n#include <cstdint>',
        cuda_src=_strided_source(output, dim, shape[dim], tuple(l[1:] for l in layouts)), backend='rocm'))


def stack(xs, dim):
    geometry = _geometry(xs, dim, stack=True)
    if geometry is None:
        return None
    return _copy(xs, geometry)


def supports_join_mean(x, divisor=None):
    return (divisor is not None and isinstance(x, jt.Var)
            and getattr(x, '_rocm_join_mean_provenance', None) is not None)


def join_mean(x, divisor=None):
    """Fold a still-pending dense FP32 join directly from its operands."""
    if not supports_join_mean(x, divisor):
        return None
    output_id, operand_versions = x._rocm_join_mean_provenance
    if (x.id != output_id or x.is_finished or x._autograd_version()
            or x._has_view_provenance()
            or not x.is_stop_grad() or not x._storage_is_contiguous()
            or x.compile_options or jt.flags.amp_reg
            or x.numel() != divisor or x._producer_name() != 'code'):
        return None
    # Read the exact Var inputs of the live graph atomically. Any extra
    # dependency or change in the producer's inputs keeps the original mean.
    inputs = x._inputs()
    if tuple((v.id, v._autograd_version()) for v in inputs) != operand_versions:
        return None
    if (x.is_finished or _output_requires_grad(inputs)
            or any(not v._storage_is_contiguous() or v.numel() <= 0 for v in inputs)
            or sum(v.numel() for v in inputs) != divisor):
        return None
    backend, device = jt.core.dispatch_context(inputs)
    if (backend != 'rocm' or device != jt.current_device()
            or jt.core.dispatch_context([x]) != (backend, device)):
        return None
    size = max(v.numel() for v in inputs)
    blocks = min(_MEAN_MAX_BLOCKS, (size + _MEAN_TILE - 1) // _MEAN_TILE)
    # Accumulate unscaled partial sums first so tiny normal/subnormal values
    # do not underflow when pre-multiplied by 1/total, and retain a power-of-two
    # pre-scaled fallback chain for finite sums that overflow FP32.
    result, _ = _stop_grad_outputs(jt.code(
        [(), (blocks * len(inputs), 2)], ['float32', 'float32'], inputs,
        cuda_header=_MEAN_HEADER, cuda_src=_mean_source(len(inputs)), backend='rocm'))
    return result


@lru_cache(maxsize=32)
def _mean_source(count):
    pointers = ', '.join(f'in{i}_p' for i in range(count))
    sizes = ', '.join(f'unsigned(in{i}->num)' for i in range(count))
    return r'''
    __global__ __launch_bounds__(256) static void join_mean_partial(JoinMeanArgs<%(count)d> args,
                                              float2* partial, float pre_scale) {
        constexpr unsigned tile = %(tile)d;
        const unsigned input = blockIdx.y;
        const float* source = args.ptr[input];
        const unsigned length = args.size[input];
        float accumulators[8] = {};
        float scaled[8] = {};
        const bool aligned = (reinterpret_cast<uintptr_t>(source) & 15) == 0;
        for (unsigned base = blockIdx.x * tile; base < length; base += gridDim.x * tile) {
            if (aligned && length - base >= tile) {
                // Two coalesced 16-byte loads per lane instead of eight
                // scalar loads. Keep independent FP32 accumulation chains.
                const auto* packed = reinterpret_cast<const float4*>(source + base);
                const float4 a = packed[threadIdx.x];
                const float4 b = packed[threadIdx.x + blockDim.x];
                accumulators[0] += a.x;
                accumulators[1] += a.y;
                accumulators[2] += a.z;
                accumulators[3] += a.w;
                accumulators[4] += b.x;
                accumulators[5] += b.y;
                accumulators[6] += b.z;
                accumulators[7] += b.w;
                scaled[0] += a.x * pre_scale;
                scaled[1] += a.y * pre_scale;
                scaled[2] += a.z * pre_scale;
                scaled[3] += a.w * pre_scale;
                scaled[4] += b.x * pre_scale;
                scaled[5] += b.y * pre_scale;
                scaled[6] += b.z * pre_scale;
                scaled[7] += b.w * pre_scale;
            } else {
                #pragma unroll
                for (unsigned item = 0; item < 8; ++item) {
                    const unsigned index = base + item * blockDim.x + threadIdx.x;
                    if (index < length) {
                        const float v = source[index];
                        accumulators[item] += v;
                        scaled[item] += v * pre_scale;
                    }
                }
            }
        }
        float total = ((accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]))
                    + ((accumulators[4] + accumulators[5]) + (accumulators[6] + accumulators[7]));
        float total_scaled = ((scaled[0] + scaled[1]) + (scaled[2] + scaled[3]))
                           + ((scaled[4] + scaled[5]) + (scaled[6] + scaled[7]));
        const float2 reduced = join_mean_block_sum(float2{total, total_scaled});
        if (threadIdx.x == 0) partial[input * gridDim.x + blockIdx.x] = reduced;
        return;
    }
    __global__ __launch_bounds__(256) static void join_mean_finish(
            const float2* partial, float* out, unsigned count, unsigned total_elements, double post_scale) {
        float2 acc{0.f, 0.f};
        for (unsigned index = threadIdx.x; index < count; index += blockDim.x) {
            const float2 p = partial[index];
            acc.x += p.x;
            acc.y += p.y;
        }
        acc = join_mean_block_sum(acc);
        if (threadIdx.x == 0) {
            out[0] = isfinite(acc.x)
                ? float(double(acc.x) / double(total_elements))
                : float(double(acc.y) * post_scale);
        }
        return;
    }
    JoinMeanArgs<%(count)d> args{{%(pointers)s}, {%(sizes)s}};
    unsigned total = 0, longest = 0;
    for (unsigned n : args.size) { total += n; longest = std::max(longest, n); }
    const unsigned blocks = std::min(%(max_blocks)du, (longest + %(tile)d - 1) / %(tile)d);
    double pow2 = 1.0;
    while (pow2 < double(total)) pow2 *= 2.0;
    const float pre_scale = float(1.0 / pow2);
    const double post_scale = pow2 / double(total);
    auto* partial_ptr = reinterpret_cast<float2*>(out1_p);
    join_mean_partial<<<dim3(blocks, %(count)d), 256>>>(args, partial_ptr, pre_scale);
    join_mean_finish<<<1, 256>>>(partial_ptr, out0_p, blocks * %(count)d, total, post_scale);
    CHECK(hipGetLastError() == hipSuccess);
    ''' % dict(count=count, pointers=pointers, sizes=sizes,
               tile=_MEAN_TILE, max_blocks=_MEAN_MAX_BLOCKS)


_MEAN_HEADER = r'''
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace jittor {
template<int N> struct JoinMeanArgs { const float* ptr[N]; unsigned size[N]; };
__device__ static float2 join_mean_block_sum(float2 value) {
    constexpr unsigned width = 32;
    const unsigned lane = threadIdx.x % width;
    const unsigned wave = threadIdx.x / width;
    __shared__ float2 sums[8];
    for (unsigned step = width / 2; step; step /= 2) {
        value.x += __shfl_down(value.x, step, width);
        value.y += __shfl_down(value.y, step, width);
    }
    if (lane == 0) sums[wave] = value;
    __syncthreads();
    if (wave == 0) {
        value = lane < 8 ? sums[lane] : float2{0.f, 0.f};
        for (unsigned step = width / 2; step; step /= 2) {
            value.x += __shfl_down(value.x, step, width);
            value.y += __shfl_down(value.y, step, width);
        }
    }
    return value;
}
}
'''
