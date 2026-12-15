"""Batched native HIP prefix scans; each lane walks one independent scan."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


# DTK 26.10/gfx928 currently also rounds native FP64 elementwise math to
# FP32. Do not advertise a new FP64 scan path without strict device evidence;
# the existing rocPRIM/portable providers retain that dtype.
_DTYPES = frozenset(('float16', 'bfloat16', 'float32',
                     'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'))


def _supported(x, dim):
    return (isinstance(x, jt.Var) and dtype_name(x.dtype) in _DTYPES
            and not jt.flags.amp_reg and 0 <= dim < max(1, x.ndim)
            and x.numel() <= 2147483647
            and all(n >= 0 for n in x.shape))


def supported_sum(x, dim):
    if not _supported(x, dim):
        return False
    if not x.ndim or not x.numel():
        return True
    width = x.shape[dim]
    # A long vector with few rows is the regime where rocPRIM's existing
    # intra-row parallel scan is useful. Multiple short, independent scans
    # should never allocate workspace or enqueue a kernel per row.
    return (dtype_name(x.dtype) not in ('float32', 'int32', 'int64')
            or width <= 128 or x.numel() // width >= 128)


def supported_rows(x, reverse=False):
    return x.ndim in (1, 2) and supported_sum(x, x.ndim - 1)


def supported_product(x, dim):
    return _supported(x, dim)


def _acc_type(dtype):
    return {'float16': 'float', 'bfloat16': 'float', 'float32': 'float',
            # Modular integer arithmetic has no signed-overflow UB.
            'int8': 'unsigned int', 'uint8': 'unsigned int',
            'int16': 'unsigned int', 'uint16': 'unsigned int',
            'int32': 'uint32_t', 'uint32': 'uint32_t',
            'int64': 'uint64_t', 'uint64': 'uint64_t'}[dtype]


_HEADER = '#include <hip/hip_runtime.h>\n#include <stdint.h>\n#include <algorithm>'


# Last-axis scans have a different memory access pattern from column scans:
# consecutive lanes of the serial kernel touch different cache lines. Stage
# a tile of rows with coalesced loads, transpose into LDS, then walk each row
# in its original order. The extra column avoids a 32-bank conflict when
# transposing a power-of-two row width. No reassociation of floating point
# sums/products (including signed zeros and nonfinite values) is necessary.
def _row_tile_source(operation, reverse):
    coordinate = 'width - 1 - k' if reverse else 'k'
    return r'''
__global__ __launch_bounds__(64) static void hip_scan_row_tile(
        const in0_type* x, out0_type* y, unsigned int width, unsigned int scans) {
    constexpr unsigned int rows = 32, pitch = rows + 1;
    extern __shared__ float tile[];
    const unsigned int base = blockIdx.x * rows;
    const unsigned int valid = min(rows, scans - base);
    for (unsigned int i = threadIdx.x; i < valid * width; i += blockDim.x)
        tile[(i %% width) * pitch + i / width] = x[base * width + i];
    __syncthreads();
    if (threadIdx.x < valid) {
        float value = 0.f;
        for (unsigned int k = 0; k < width; ++k) {
            const unsigned int offset = (%(coordinate)s) * pitch + threadIdx.x;
            const float item = tile[offset];
            value = k == 0 ? item : value %(op)s item;
            tile[offset] = value;
        }
    }
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < valid * width; i += blockDim.x)
        y[base * width + i] = tile[(i %% width) * pitch + i / width];
    return;
}
''' % dict(coordinate=coordinate, op=operation)


_ROW_TILE_DISPATCH = r'''
    if (inner == 1 && width >= 16 && width <= 128 && scans >= 256) {
        hip_scan_row_tile<<<(scans+31)/32,64,33*width*sizeof(float)>>>(in0_p,out0_p,width,scans);
    } else
'''


@lru_cache(maxsize=128)
def _source(dim, dtype, product, reverse):
    operation = '*' if product else '+'
    coordinate = 'width - 1 - k' if reverse else 'k'
    return r'''
__global__ __launch_bounds__(256) static void hip_batched_scan(const in0_type* x, out0_type* y,
        unsigned int width, unsigned int inner, unsigned int scans) {
    using Acc = %(acc)s;
    unsigned int scan = blockIdx.x * blockDim.x + threadIdx.x;
    if (scan >= scans) return;
    const unsigned int base = scan / inner * width * inner + scan %% inner;
    // The first element is copied rather than multiplying by 1 / adding 0;
    // a width-one scan in particular preserves signed zeros.
    Acc value = Acc(0);
    for (unsigned int k = 0; k < width; ++k) {
        const unsigned int offset = base + (%(coordinate)s) * inner;
        const Acc item = Acc(x[offset]);
        value = k == 0 ? item : value %(op)s item;
        y[offset] = out0_type(value);
    }
    return;
}
%(tile_kernel)s
const unsigned int width = in0->shape[%(dim)d];
unsigned int inner = 1;
for (int d = %(dim)d + 1; d < in0->shape.size(); ++d) inner *= in0->shape[d];
const unsigned int scans = in0->num / width;
if (scans) {
    %(tile_dispatch)s
    hip_batched_scan<<<(scans+255)/256,256>>>(in0_p,out0_p,width,inner,scans);
    CHECK(hipGetLastError()==hipSuccess);
}
''' % dict(acc=_acc_type(dtype), coordinate=coordinate, op=operation, dim=dim,
           tile_kernel=_row_tile_source(operation, reverse) if dtype == 'float32' else '',
           tile_dispatch=_ROW_TILE_DISPATCH if dtype == 'float32' else '')


def _scan(x, dim, product=False, reverse=False):
    if not x.ndim or not x.numel() or x.shape[dim] == 1:
        return x.clone()
    if not x._storage_is_contiguous():
        x = x.contiguous()
    return jt.code(x.shape, x.dtype, [x], cuda_header=_HEADER,
                   cuda_src=_source(dim, dtype_name(x.dtype), product, reverse), backend='rocm')


class _AxisSum(jt.Function):
    def __init__(self, dim, reverse=False):
        self.dim = dim
        self.reverse = reverse

    def execute(self, x):
        return _scan(x, self.dim, reverse=self.reverse)

    def grad(self, seed):
        return None if seed is None else _AxisSum(self.dim, not self.reverse)(seed)


def cumsum(x, dim):
    if not _output_requires_grad(x):
        return _stop_grad_outputs(_scan(x, dim))
    return _AxisSum(dim)(x)


def scan_rows(x, reverse=False):
    # misc.scan_2d is owned by the public _Cumsum Function; it is only a
    # backend kernel, and the caller records the transpose scan derivative.
    return _scan(x, x.ndim - 1, reverse=reverse)


@lru_cache(maxsize=64)
def _backward_source(dim, dtype):
    narrow_prefix = int(dtype in ('float16', 'bfloat16'))
    prefix_arg = ', float* prefix_buf' if narrow_prefix else ''
    prefix_pass = ', out1_p' if narrow_prefix else ''
    write_prefix = 'prefix_buf[offset] = running;' if narrow_prefix else ''
    read_prefix = ('prefix_buf[offset]' if narrow_prefix
                   else '(i > 0 ? Acc(y[base + unsigned(i - 1) * inner]) : Acc(1))')
    return r'''
__global__ static void hip_cumprod_backward(const in0_type* x, const in1_type* y,
        const in2_type* g, out0_type* dx%(prefix_arg)s, unsigned int width,
        unsigned int inner, unsigned int scans) {
    using Acc = %(acc)s;
    const unsigned int step = gridDim.x * blockDim.x;
    for (unsigned int scan = blockIdx.x * blockDim.x + threadIdx.x; scan < scans; scan += step) {
        const unsigned int base = scan / inner * width * inner + scan %% inner;
        unsigned int first_zero = width, second_zero = width;
        Acc running = Acc(1);
        for (unsigned int i = 0; i < width; ++i) {
            const unsigned int offset = base + i * inner;
            %(write_prefix)s
            const Acc xi = Acc(x[offset]);
            if (xi == Acc(0)) {
                if (first_zero == width) {
                    first_zero = i;
                } else if (second_zero == width) {
                    second_zero = i;
                    if (!%(narrow_prefix)d) break;
                }
            }
            running *= xi;
        }
        // Mask factors and seeds at and after the second zero: every omitted
        // product there still retains at least one exact zero factor, avoiding
        // spurious NaNs from unrelated nonfinite values past two zeros while
        // preserving single-zero Inf*0 and NaN*0 boundary behavior.
        for (unsigned int i = second_zero; i < width; ++i)
            dx[base + i * inner] = out0_type(0);
        if (second_zero > 0) {
            const unsigned int last = (second_zero < width ? second_zero : width) - 1;
            Acc suffix = Acc(0);
            for (int i = int(last); i >= 0; --i) {
                const unsigned int offset = base + unsigned(i) * inner;
                if (unsigned(i) == last) {
                    suffix = Acc(g[offset]);
                } else {
                    suffix = Acc(g[offset]) + Acc(x[base + unsigned(i + 1) * inner]) * suffix;
                }
                const Acc pref = %(read_prefix)s;
                dx[offset] = out0_type(pref * suffix);
            }
        }
    }
}
const unsigned int width = in0->shape[%(dim)d];
unsigned int inner = 1;
for (int d = %(dim)d + 1; d < in0->shape.size(); ++d) inner *= in0->shape[d];
const unsigned int scans = in0->num / width;
if (scans) {
    const unsigned int blocks = std::min<unsigned int>((scans + 255) / 256, 65535u);
    hip_cumprod_backward<<<blocks,256>>>(in0_p,in1_p,in2_p,out0_p%(prefix_pass)s,width,inner,scans);
    CHECK(hipGetLastError()==hipSuccess);
}
''' % dict(dim=dim, acc=_acc_type(dtype), narrow_prefix=narrow_prefix,
           prefix_arg=prefix_arg, prefix_pass=prefix_pass,
           write_prefix=write_prefix, read_prefix=read_prefix)


def _slice(x, dim, begin, end):
    indices = [slice(None)] * x.ndim
    indices[dim] = slice(begin, end)
    return x[tuple(indices)]


def _join(left, right, dim):
    return jt.concat((left, right), dim=dim)


def _affine_scan(a, b, dim, reverse):
    """Differentiable scan of z_i=a_i+b_i*z_{i-1} (or z_{i+1})."""
    n = a.shape[dim]
    step = 1
    while step < n:
        if reverse:
            a = _join(_slice(a, dim, 0, n-step) + _slice(b, dim, 0, n-step)*_slice(a, dim, step, n),
                      _slice(a, dim, n-step, n), dim)
            b = _join(_slice(b, dim, 0, n-step)*_slice(b, dim, step, n), _slice(b, dim, n-step, n), dim)
        else:
            a = _join(_slice(a, dim, 0, step),
                      _slice(a, dim, step, n) + _slice(b, dim, step, n)*_slice(a, dim, 0, n-step), dim)
            b = _join(_slice(b, dim, 0, step), _slice(b, dim, step, n)*_slice(b, dim, 0, n-step), dim)
        step *= 2
    return a


class _ProductGrad(jt.Function):
    """Native first-order scan backward; higher orders use the polynomial JVP."""
    def __init__(self, dim):
        self.dim = dim

    def execute(self, x, seed, y):
        self.x, self.seed = x, seed
        dtype = dtype_name(x.dtype)
        tensors = [v if v._storage_is_contiguous() else v.contiguous() for v in (x, y, seed)]
        if dtype in ('float16', 'bfloat16'):
            dx, _ = jt.code([x.shape, x.shape], [x.dtype, 'float32'], tensors,
                            cuda_header=_HEADER, cuda_src=_backward_source(self.dim, dtype),
                            backend='rocm')
            return dx
        return jt.code(x.shape, x.dtype, tensors, cuda_header=_HEADER,
                       cuda_src=_backward_source(self.dim, dtype), backend='rocm')

    def grad(self, h):
        if h is None:
            return None, None, None
        dim = self.dim
        # Differentiate the product recurrences, not the division or zero
        # masking used by the efficient first-order formula. At exact zeros
        # this is the polynomial derivative and includes the nonzero mixed
        # partials through two distinct omitted factors.
        orig = self.x.dtype
        acc = 'float32' if dtype_name(orig) in ('float16', 'bfloat16') else orig
        x, g, h = [v.cast(acc) for v in (self.x, self.seed, h)]
        n = x.shape[dim]
        first = _slice(x, dim, 0, 1)
        ones, zeros = jt.ones_like(first), jt.zeros_like(first)
        prefix = _join(ones, _Product(dim)(_slice(x, dim, 0, n-1)), dim)
        prefix_jvp = _affine_scan(prefix*h, x, dim, False)
        exclusive_jvp = _join(zeros, _slice(prefix_jvp, dim, 0, n-1), dim)
        coeff = _join(_slice(x, dim, 1, n), ones, dim)
        suffix = _affine_scan(g, coeff, dim, True)
        suffix_term = _join(_slice(h, dim, 1, n)*_slice(suffix, dim, 1, n), zeros, dim)
        suffix_jvp = _affine_scan(suffix_term, coeff, dim, True)
        return (exclusive_jvp*suffix + prefix*suffix_jvp).cast(orig), prefix_jvp.cast(self.seed.dtype), None


class _Product(jt.Function):
    def __init__(self, dim):
        self.dim = dim

    def execute(self, x):
        self.x = x
        self.y = _scan(x, self.dim, product=True)
        return self.y

    def grad(self, seed):
        if seed is None:
            return None
        if not self.x.ndim or not self.x.numel() or self.x.shape[self.dim] == 1:
            return seed
        return _ProductGrad(self.dim)(self.x, seed, self.y)


def cumprod(x, dim):
    if not _output_requires_grad(x):
        return _stop_grad_outputs(_scan(x, dim, product=True))
    return _Product(dim)(x)
