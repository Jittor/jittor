"""Small batched triangular solves on HIP, without host status reads."""

from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


# Each lane owns one complete RHS column. The only sequential dependency is
# along that column; different columns, matrices and column tiles are independent.
# Limit the matrix order so the entire column tile fits into shared memory.
_MAX_ORDER = 128
_TILE = 64


def supported(a, b, upper, unitriangular):
    return (isinstance(a, jt.Var) and isinstance(b, jt.Var)
            and dtype_name(a.dtype) == dtype_name(b.dtype) == "float32"
            and not jt.flags.amp_reg and not _output_requires_grad(a, b)
            and type(upper) is bool and type(unitriangular) is bool
            and a.ndim >= 2 and b.ndim >= 2
            and a.shape[-2] == a.shape[-1] == b.shape[-2]
            and tuple(a.shape[:-2]) == tuple(b.shape[:-2])
            and 0 <= a.shape[-1] <= _MAX_ORDER)


@lru_cache(maxsize=4)
def _source(upper, unitriangular):
    # A unit triangular solve must never read the diagonal (which is allowed
    # to contain NaN), and neither kind of solve may read the opposite triangle.
    row = "order - 1 - step" if upper else "step"
    previous = "order - 1 - j" if upper else "j"
    divide = "" if unitriangular else "value /= a[row * order + row];"
    return r'''
    __global__ static void hip_triangular_solve(
            const float* a, const float* b, float* x,
            int order, long long cols, long long tiles) {
        const int lane = threadIdx.x;
        const long long batch = (long long)blockIdx.x / tiles;
        const long long col = ((long long)blockIdx.x %% tiles) * %(tile)d + lane;
        if (col >= cols) return;
        a += batch * order * order;
        b += batch * order * cols;
        x += batch * order * cols;
        // One distinct shared-memory column per thread, with no inter-thread
        // dependencies. Consecutive lanes also read/write contiguous B/X.
        extern __shared__ float solved[];
        for (int step = 0; step < order; ++step) {
            const int row = %(row)s;
            float value = b[(long long)row * cols + col];
            for (int j = 0; j < step; ++j) {
                const int previous = %(previous)s;
                value = fmaf(-a[row * order + previous],
                             solved[j * %(tile)d + lane], value);
            }
            %(divide)s
            solved[step * %(tile)d + lane] = value;
            x[(long long)row * cols + col] = value;
        }
    }
    const int order = in0->shape[in0->shape.size()-1];
    const long long cols = in1->shape[in1->shape.size()-1];
    if (order && cols && in1->num) {
        const long long batches = in0->num / order / order;
        const long long tiles = (cols + %(tile)d - 1) / %(tile)d;
        CHECK(batches <= 2147483647LL / tiles);
        hip_triangular_solve<<<batches * tiles, %(tile)d,
            order * %(tile)d * sizeof(float)>>>(in0_p, in1_p, out0_p, order, cols, tiles);
        CHECK(hipGetLastError() == hipSuccess);
    }
    ''' % dict(row=row, previous=previous, divide=divide, tile=_TILE)


def solve_triangular(a, b, upper, unitriangular):
    if not supported(a, b, upper, unitriangular):
        return None
    # CodeOp arguments are dense. For right-sided solves and views, materialize
    # exactly the given logical values, rather than indexing a base allocation.
    a = a if a._storage_is_contiguous() else a.contiguous()
    b = b if b._storage_is_contiguous() else b.contiguous()
    return _stop_grad_outputs(jt.code(b.shape, b.dtype, [a, b],
        cuda_header='#include <hip/hip_runtime.h>',
        cuda_src=_source(upper, unitriangular)))


_UNIT_TRIL_INV_SRC = r'''
__global__ __launch_bounds__(64) static void hip_unit_tril_inv(
        const float* __restrict__ a, float* __restrict__ y, int order) {
    const int col = threadIdx.x;
    if (col >= order) return;
    const long long batch = blockIdx.x;
    a += batch * order * order;
    y += batch * order * order;
    extern __shared__ float solved[];
    for (int row = 0; row < order; ++row) {
        float val = (row == col) ? 1.0f : 0.0f;
        if (row > col) {
            for (int j = col; j < row; ++j)
                val = fmaf(a[row * order + j], solved[j * 64 + col], val);
        }
        solved[row * 64 + col] = val;
        y[row * order + col] = val;
    }
}
const int order = in0->shape[in0->shape.size() - 1];
if (order > 0 && in0->num > 0) {
    const long long batches = in0->num / ((long long)order * order);
    CHECK(batches <= 2147483647LL);
    hip_unit_tril_inv<<<(unsigned)batches, 64, (size_t)order * 64 * sizeof(float)>>>(in0_p, out0_p, order);
    CHECK(hipGetLastError() == hipSuccess);
}
'''


class _UnitLowerTriangularInverse(jt.Function):
    """Differentiable Y = (I - A)^{-1} for strictly lower-triangular A (order <= 64)."""

    def execute(self, a):
        ac = a if a._storage_is_contiguous() else a.contiguous()
        y = jt.code(ac.shape, 'float32', [ac],
                    cuda_header='#include <hip/hip_runtime.h>',
                    cuda_src=_UNIT_TRIL_INV_SRC, backend='rocm')
        self.saved = y
        return y

    def grad(self, dy):
        y = self.saved
        dy_f = dy if dtype_name(dy.dtype) == 'float32' else dy.float32()
        yt = y.transpose(-1, -2)
        da = jt.tril(jt.matmul(jt.matmul(yt, dy_f), yt), -1)
        da._set_first_order_only()
        return da


def unit_lower_triangular_inverse(a):
    """Compute Y = (I - A)^{-1} for strictly lower-triangular FP32 A (order <= 64)."""
    if (not isinstance(a, jt.Var) or dtype_name(a.dtype) != 'float32'
            or a.ndim < 2 or a.shape[-2] != a.shape[-1] or not 1 <= a.shape[-1] <= 64):
        return None
    if not _output_requires_grad(a):
        ac = a if a._storage_is_contiguous() else a.contiguous()
        return _stop_grad_outputs(jt.code(ac.shape, 'float32', [ac],
            cuda_header='#include <hip/hip_runtime.h>',
            cuda_src=_UNIT_TRIL_INV_SRC, backend='rocm'))
    return _UnitLowerTriangularInverse()(a)
