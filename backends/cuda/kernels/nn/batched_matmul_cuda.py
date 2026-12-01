"""FP32 CUDA batched matrix multiplication for small and tiny output tiles."""

from functools import lru_cache
from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._runtime.dispatch import optional_kernel


def _supports_narrow_batched_matmul(a, b):
    if (a.ndim < 3 or a.ndim != b.ndim or a.shape[:-2] != b.shape[:-2]
            or a.shape[-1] != b.shape[-2] or a.dtype != b.dtype):
        return False
    batch = prod(a.shape[:-2])
    rows, inner = a.shape[-2:]
    columns = b.shape[-1]
    # A wide vendor tile leaves too few blocks when both output axes and
    # the batch are small. A row tile of eight exposes more parallel work.
    return (2 <= batch <= 32 and 16 <= rows <= 128 and 16 <= columns <= 32
            and 64 <= inner <= 2048
            and a._storage_is_contiguous() and b._storage_is_contiguous()
            and not (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)
            and jt.core.float32_precision_state()[0] == "highest")


_SOURCE = r"""
constexpr int tile_rows = 8;
constexpr int tile_columns = 32;
constexpr int tile_inner = 64;

__global__ static void narrow_batched_product(const float* a, const float* b, float* c,
                                              int rows, int columns, int inner) {
    __shared__ float left[tile_rows][tile_inner];
    __shared__ float right[tile_inner][tile_columns];
    const int x = threadIdx.x, y = threadIdx.y;
    const int row = blockIdx.y * tile_rows + y;
    const int column = x;
    a += int64_t(blockIdx.z) * rows * inner;
    b += int64_t(blockIdx.z) * inner * columns;
    c += int64_t(blockIdx.z) * rows * columns;
    float value = 0.0f;
    for (int start = 0; start < inner; start += tile_inner) {
        for (int k = x; k < tile_inner; k += tile_columns)
            left[y][k] = row < rows && start + k < inner ? a[row * inner + start + k] : 0.0f;
        for (int k = y; k < tile_inner; k += tile_rows)
            right[k][x] = column < columns && start + k < inner
                ? b[(start + k) * columns + column] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < tile_inner; ++k)
            value = __fmaf_rn(left[y][k], right[k][x], value);
        __syncthreads();
    }
    if (row < rows && column < columns) c[row * columns + column] = value;
}
"""


@optional_kernel("nn.narrow_batched_matmul", "cuda", dtypes=("float32",),
                 supports=_supports_narrow_batched_matmul)
def narrow_batched_matmul(a, b):
    rows, inner = a.shape[-2:]
    columns = b.shape[-1]
    source = f"""
    const dim3 threads(tile_columns, tile_rows);
    const dim3 blocks(1, ({rows} + tile_rows - 1) / tile_rows, {prod(a.shape[:-2])});
    narrow_batched_product<<<blocks, threads>>>(in0_p, in1_p, out0_p, {rows}, {columns}, {inner});
    CHECK(0 == cudaGetLastError());
    """
    return jt.code((*a.shape[:-1], columns), a.dtype, [a, b],
                   cuda_header=_SOURCE, cuda_src=source, backend="cuda")


def _supports_short_batched_matmul(a, b, transposed_right):
    if (a.ndim < 3 or a.ndim != b.ndim or a.shape[:-2] != b.shape[:-2]
            or a.dtype != b.dtype
            or jt.flags.amp_reg & ~jt.amp_flags.keep_reduce
            or jt.core.float32_precision_state()[0] != "highest"):
        return False
    rows, inner = a.shape[-2:]
    columns, right_inner = b.shape[-2:] if transposed_right else b.shape[-2:][::-1]
    return (inner == right_inner and 16 <= inner <= 64
            and 16 <= rows <= 64 and 16 <= columns <= 64
            and 32 <= prod(a.shape[:-2]) <= 65535)


_SHORT_PRODUCT = r"""
struct BatchMatrix {
    int batches_per_group;
    int64_t outer_stride, inner_stride, row_stride, offset;

    __device__ int64_t batch_offset(int batch) const {
        return offset + (batch / batches_per_group) * outer_stride
            + (batch % batches_per_group) * inner_stride;
    }
};

template<int Rows, int Columns, int Inner, bool TransposedRight>
__global__ static void short_batched_product(const float* a, const float* b, float* c,
                                             BatchMatrix left, BatchMatrix right) {
    constexpr int TileRows = 16;
    constexpr int TileCols = 32;
    constexpr int TileInner = Inner <= 32 ? 32 : 64;
    __shared__ float lhs[TileRows][TileInner];
    __shared__ float rhs[TileInner][TileCols + 1];

    a += left.batch_offset(blockIdx.z);
    b += right.batch_offset(blockIdx.z);
    c += (size_t)blockIdx.z * Rows * Columns;
    const int first_row = blockIdx.y * TileRows;
    const int first_col = blockIdx.x * TileCols;
    for (int item = threadIdx.x; item < TileRows * TileInner; item += 256) {
        const int r = item / TileInner, k = item % TileInner;
        lhs[r][k] = first_row + r < Rows && k < Inner
            ? a[(first_row + r) * left.row_stride + k] : 0.0f;
    }
    for (int item = threadIdx.x; item < TileInner * TileCols; item += 256) {
        const int k = TransposedRight ? item % TileInner : item / TileCols;
        const int col = TransposedRight ? item / TileInner : item % TileCols;
        const int j = first_col + col;
        rhs[k][col] = k < Inner && j < Columns
            ? b[TransposedRight ? j * right.row_stride + k : k * right.row_stride + j] : 0.0f;
    }
    __syncthreads();
    const int row = threadIdx.x / TileCols;
    const int col = threadIdx.x % TileCols;
    if (first_col + col >= Columns) return;
    float upper = 0.0f, lower = 0.0f;
    #pragma unroll
    for (int k = 0; k < Inner; ++k) {
        const float value = rhs[k][col];
        upper = __fmaf_rn(lhs[row][k], value, upper);
        lower = __fmaf_rn(lhs[row + 8][k], value, lower);
    }
    if (first_row + row < Rows)
        c[(first_row + row) * Columns + first_col + col] = upper;
    if (first_row + row + 8 < Rows)
        c[(first_row + row + 8) * Columns + first_col + col] = lower;
}
"""


def _batch_matrix(tensor):
    if tensor._storage_is_contiguous():
        rows, cols = tensor.shape[-2:]
        return tensor, (1, rows * cols, 0, cols, 0)
    if tensor.ndim > 4:
        return None
    from .fused_attention_f32_cuda import _dense_storage_layout

    layout = _dense_storage_layout(tensor)
    if layout is None:
        return None
    base, strides, offset = layout
    outer = strides[0] if tensor.ndim == 4 else 0
    return base, (tensor.shape[-3], outer, strides[-3], strides[-2], offset)


@optional_kernel("nn.short_batched_matmul", "cuda", dtypes=("float32",),
                 supports=_supports_short_batched_matmul)
def short_batched_matmul(a, b, transposed_right):
    left, right = _batch_matrix(a), _batch_matrix(b)
    if left is None or right is None:
        return None
    left_root, left_layout = left
    right_root, right_layout = right
    rows, inner = a.shape[-2:]
    columns = b.shape[-2] if transposed_right else b.shape[-1]
    transposed = "true" if transposed_right else "false"
    source = f"""
    const dim3 blocks(({columns} + 31) / 32, ({rows} + 15) / 16, {prod(a.shape[:-2])});
    short_batched_product<{rows}, {columns}, {inner}, {transposed}><<<blocks, 256>>>(
        in0_p, in1_p, out0_p,
        BatchMatrix{{{', '.join(map(str, left_layout))}}},
        BatchMatrix{{{', '.join(map(str, right_layout))}}});
    CHECK(0 == cudaGetLastError());
    """
    return jt.code((*a.shape[:-1], columns), a.dtype, [left_root, right_root],
                   cuda_header=_SHORT_PRODUCT, cuda_src=source, backend="cuda")


# ---------------------------------------------------------------------------
# Tiny batched FP32 matmul (M, N, K <= 8, B >= 32) — forward & backward
# ---------------------------------------------------------------------------

_TINY_BMM_HEADER = r"""
template<int Rows, int Cols, int Inner, bool TransA, bool TransB, bool BcastA, bool BcastB>
__global__ static void tiny_batched_product(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c,
        int64_t batches,
        float alpha) {
    const int64_t batch = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batches) return;
    const float* ap = a + (BcastA ? 0 : batch * (int64_t)(Rows * Inner));
    const float* bp = b + (BcastB ? 0 : batch * (int64_t)(Inner * Cols));
    float* cp = c + batch * (int64_t)(Rows * Cols);

    float b_reg[Inner * Cols];
    #pragma unroll
    for (int k = 0; k < Inner; ++k) {
        #pragma unroll
        for (int j = 0; j < Cols; ++j) {
            b_reg[k * Cols + j] = TransB ? bp[j * Inner + k] : bp[k * Cols + j];
        }
    }
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        float a_row[Inner];
        #pragma unroll
        for (int k = 0; k < Inner; ++k) {
            a_row[k] = TransA ? ap[k * Rows + i] : ap[i * Inner + k];
        }
        #pragma unroll
        for (int j = 0; j < Cols; ++j) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < Inner; ++k) {
                acc = __fmaf_rn(a_row[k], b_reg[k * Cols + j], acc);
            }
            cp[i * Cols + j] = (alpha == 1.0f) ? acc : (acc * alpha);
        }
    }
}
"""


@lru_cache(maxsize=256)
def _tiny_bmm_src(rows, cols, inner, trans_a, trans_b, bcast_a, bcast_b):
    ta = "true" if trans_a else "false"
    tb = "true" if trans_b else "false"
    ba = "true" if bcast_a else "false"
    bb = "true" if bcast_b else "false"
    return f"""
    const int64_t batches = out0->num / ({rows} * {cols});
    const float alpha_val = (float)data.at("alpha");
    if (batches > 0) {{
        constexpr int threads = 128;
        const int blocks = (int)((batches + threads - 1) / threads);
        tiny_batched_product<{rows}, {cols}, {inner}, {ta}, {tb}, {ba}, {bb}>
            <<<blocks, threads>>>(in0_p, in1_p, out0_p, batches, alpha_val);
        CHECK(0 == cudaGetLastError());
    }}
    """


def _check_tiny_bmm_shapes(a, b, trans_a, trans_b):
    if (a.ndim < 3 or a.ndim != b.ndim
            or a.placement_backend != 1 or b.placement_backend != 1
            or a.device_id != b.device_id
            or _dtype_name(a.dtype) != "float32" or _dtype_name(b.dtype) != "float32"
            or (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)):
        return None
    if not (a._storage_is_contiguous() and b._storage_is_contiguous()):
        return None
    a_bshape = tuple(int(s) for s in a.shape[:-2])
    b_bshape = tuple(int(s) for s in b.shape[:-2])
    if a_bshape == b_bshape:
        out_bshape = a_bshape
        bcast_a = bcast_b = False
    else:
        ba = prod(a_bshape)
        bb = prod(b_bshape)
        if ba == 1 and bb >= 32:
            out_bshape = b_bshape
            bcast_a, bcast_b = True, False
        elif bb == 1 and ba >= 32:
            out_bshape = a_bshape
            bcast_a, bcast_b = False, True
        else:
            return None
    batches = prod(out_bshape)
    if batches < 32:
        return None
    a_r, a_c = int(a.shape[-2]), int(a.shape[-1])
    b_r, b_c = int(b.shape[-2]), int(b.shape[-1])
    rows = a_c if trans_a else a_r
    inner = a_r if trans_a else a_c
    b_inner = b_c if trans_b else b_r
    cols = b_r if trans_b else b_c
    if inner != b_inner:
        return None
    if not (1 <= rows <= 8 and 1 <= cols <= 8 and 1 <= inner <= 8):
        return None
    # Keep register pressure small: b_reg[Inner * Cols] <= 32 floats.
    if inner * cols > 32:
        return None
    return out_bshape, rows, cols, inner, bcast_a, bcast_b


def _tiny_bmm_launch(a, b, out_bshape, rows, cols, inner, trans_a, trans_b, bcast_a, bcast_b, alpha):
    src = _tiny_bmm_src(rows, cols, inner, trans_a, trans_b, bcast_a, bcast_b)
    return jt.code((*out_bshape, rows, cols), a.dtype, [a, b],
                   data={"alpha": float(alpha)},
                   cuda_header=_TINY_BMM_HEADER, cuda_src=src, backend="cuda")


class _TinyBatchedMatmulFn(jt.Function):
    def __init__(self, trans_a, trans_b, alpha, bcast_a, bcast_b, a_shape, b_shape, out_bshape, rows, cols, inner):
        self.trans_a = bool(trans_a)
        self.trans_b = bool(trans_b)
        self.alpha = float(alpha)
        self.bcast_a = bool(bcast_a)
        self.bcast_b = bool(bcast_b)
        self.a_shape = a_shape
        self.b_shape = b_shape
        self.out_bshape = out_bshape
        self.rows = rows
        self.cols = cols
        self.inner = inner

    def execute(self, a, b):
        self.a = a
        self.b = b
        return _tiny_bmm_launch(
            a, b, self.out_bshape, self.rows, self.cols, self.inner,
            self.trans_a, self.trans_b, self.bcast_a, self.bcast_b, self.alpha,
        )

    def grad(self, dout):
        a, b = self.a, self.b
        ta, tb, alpha = self.trans_a, self.trans_b, self.alpha
        if not dout._storage_is_contiguous():
            dout = dout.contiguous()
        da = None
        if not a.is_stop_grad():
            if ta:
                da = tiny_batched_matmul(b, dout, tb, True, alpha)
                if da is None:
                    da = jt.nn.functional.matrix._cublas_batched_matmul(b, dout, tb, True, alpha)
            else:
                da = tiny_batched_matmul(dout, b, False, not tb, alpha)
                if da is None:
                    da = jt.nn.functional.matrix._cublas_batched_matmul(dout, b, False, not tb, alpha)
            if self.bcast_a:
                reduce_dims = tuple(range(len(self.a_shape) - 2))
                da = da.sum(dims=reduce_dims, keepdims=True).reshape(self.a_shape)
        db = None
        if not b.is_stop_grad():
            if tb:
                db = tiny_batched_matmul(dout, a, True, ta, alpha)
                if db is None:
                    db = jt.nn.functional.matrix._cublas_batched_matmul(dout, a, True, ta, alpha)
            else:
                db = tiny_batched_matmul(a, dout, not ta, False, alpha)
                if db is None:
                    db = jt.nn.functional.matrix._cublas_batched_matmul(a, dout, not ta, False, alpha)
            if self.bcast_b:
                reduce_dims = tuple(range(len(self.b_shape) - 2))
                db = db.sum(dims=reduce_dims, keepdims=True).reshape(self.b_shape)
        return da, db


def tiny_batched_matmul(a, b, trans_a=False, trans_b=False, alpha=1.0):
    meta = _check_tiny_bmm_shapes(a, b, trans_a, trans_b)
    if meta is None:
        return None
    out_bshape, rows, cols, inner, bcast_a, bcast_b = meta
    if jt.flags.no_grad or (a.is_stop_grad() and b.is_stop_grad()):
        return _tiny_bmm_launch(
            a, b, out_bshape, rows, cols, inner,
            trans_a, trans_b, bcast_a, bcast_b, alpha,
        ).stop_grad()
    return _TinyBatchedMatmulFn(
        trans_a, trans_b, alpha, bcast_a, bcast_b,
        tuple(int(s) for s in a.shape), tuple(int(s) for s in b.shape),
        out_bshape, rows, cols, inner,
    )(a, b)


# ---------------------------------------------------------------------------
# Small-column transposed-left FP32 batched matmul:
#   A: (B, K, M) contiguous (trans_a=True -> logical (B, M, K))
#   B: (B, K, N) contiguous (trans_b=False)
#   C: (B, M, N), 1 <= N <= 8, 16 <= K <= 128, M >= 32, B >= 8
# Ideal for tile-based splat compositing (T, P, K) @ (T, K, 3/1) without copy.
# ---------------------------------------------------------------------------

_SMALL_COL_TA_HEADER = r"""
template<int Cols, int Inner>
__global__ static void small_col_ta_fwd(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c,
        int rows,
        float alpha) {
    __shared__ float sb[Inner * Cols];
    const int batch = blockIdx.y;
    const float* bp = b + (int64_t)batch * (Inner * Cols);
    for (int idx = threadIdx.x; idx < Inner * Cols; idx += blockDim.x) {
        sb[idx] = bp[idx];
    }
    __syncthreads();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* ap = a + (int64_t)batch * Inner * rows + row;
    float acc[Cols];
    #pragma unroll
    for (int n = 0; n < Cols; ++n) acc[n] = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < Inner; ++k) {
        const float av = ap[(int64_t)k * rows];
        #pragma unroll
        for (int n = 0; n < Cols; ++n) {
            acc[n] = __fmaf_rn(av, sb[k * Cols + n], acc[n]);
        }
    }
    float* cp = c + ((int64_t)batch * rows + row) * Cols;
    #pragma unroll
    for (int n = 0; n < Cols; ++n) {
        cp[n] = (alpha == 1.0f) ? acc[n] : (acc[n] * alpha);
    }
}

template<int Cols, int Inner>
__global__ static void small_col_ta_bwd_da(
        const float* __restrict__ dc,
        const float* __restrict__ b,
        float* __restrict__ da,
        int rows,
        float alpha) {
    __shared__ float sb[Inner * Cols];
    const int batch = blockIdx.y;
    const float* bp = b + (int64_t)batch * (Inner * Cols);
    for (int idx = threadIdx.x; idx < Inner * Cols; idx += blockDim.x) {
        sb[idx] = bp[idx];
    }
    __syncthreads();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* dcp = dc + ((int64_t)batch * rows + row) * Cols;
    float d_reg[Cols];
    #pragma unroll
    for (int n = 0; n < Cols; ++n) {
        d_reg[n] = (alpha == 1.0f) ? dcp[n] : (dcp[n] * alpha);
    }
    float* dap = da + (int64_t)batch * Inner * rows + row;
    #pragma unroll 4
    for (int k = 0; k < Inner; ++k) {
        float acc = 0.0f;
        #pragma unroll
        for (int n = 0; n < Cols; ++n) {
            acc = __fmaf_rn(d_reg[n], sb[k * Cols + n], acc);
        }
        dap[(int64_t)k * rows] = acc;
    }
}

template<int Cols, int Inner>
__global__ static void small_col_ta_bwd_db(
        const float* __restrict__ a,
        const float* __restrict__ dc,
        float* __restrict__ db,
        int batches,
        int rows,
        float alpha) {
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = batches * Inner;
    if (warp_id >= total) return;
    const int batch = warp_id / Inner;
    const int k = warp_id - batch * Inner;
    const float* ap = a + ((int64_t)batch * Inner + k) * rows;
    const float* dcp = dc + (int64_t)batch * rows * Cols;
    float acc[Cols];
    #pragma unroll
    for (int n = 0; n < Cols; ++n) acc[n] = 0.0f;
    for (int m = lane; m < rows; m += 32) {
        const float av = ap[m];
        const float* dc_row = dcp + (int64_t)m * Cols;
        #pragma unroll
        for (int n = 0; n < Cols; ++n) {
            acc[n] = __fmaf_rn(av, dc_row[n], acc[n]);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int n = 0; n < Cols; ++n) {
            acc[n] += __shfl_down_sync(0xffffffffu, acc[n], offset);
        }
    }
    if (lane == 0) {
        float* dbp = db + ((int64_t)batch * Inner + k) * Cols;
        #pragma unroll
        for (int n = 0; n < Cols; ++n) {
            dbp[n] = (alpha == 1.0f) ? acc[n] : (acc[n] * alpha);
        }
    }
}
"""


@lru_cache(maxsize=64)
def _small_col_ta_fwd_src(cols, inner):
    return f"""
    const int rows = (int)in0->shape[in0->shape.size() - 1];
    const int batches = (int)(in0->num / ((int64_t){inner} * rows));
    const float alpha_val = (float)data.at("alpha");
    if (batches > 0 && rows > 0) {{
        const dim3 blocks((rows + 255) / 256, batches);
        small_col_ta_fwd<{cols}, {inner}><<<blocks, 256>>>(in0_p, in1_p, out0_p, rows, alpha_val);
        CHECK(0 == cudaGetLastError());
    }}
    """


@lru_cache(maxsize=64)
def _small_col_ta_bwd_da_src(cols, inner):
    return f"""
    const int rows = (int)out0->shape[out0->shape.size() - 1];
    const int batches = (int)(out0->num / ((int64_t){inner} * rows));
    const float alpha_val = (float)data.at("alpha");
    if (batches > 0 && rows > 0) {{
        const dim3 blocks((rows + 255) / 256, batches);
        small_col_ta_bwd_da<{cols}, {inner}><<<blocks, 256>>>(in0_p, in1_p, out0_p, rows, alpha_val);
        CHECK(0 == cudaGetLastError());
    }}
    """


@lru_cache(maxsize=64)
def _small_col_ta_bwd_db_src(cols, inner):
    return f"""
    const int rows = (int)in0->shape[in0->shape.size() - 1];
    const int batches = (int)(in0->num / ((int64_t){inner} * rows));
    const float alpha_val = (float)data.at("alpha");
    if (batches > 0 && rows > 0) {{
        const int warps = batches * {inner};
        const int blocks = (warps + 7) / 8;
        small_col_ta_bwd_db<{cols}, {inner}><<<blocks, 256>>>(in0_p, in1_p, out0_p, batches, rows, alpha_val);
        CHECK(0 == cudaGetLastError());
    }}
    """


class _SmallColTransABatchedMatmulFn(jt.Function):
    def __init__(self, bshape, rows, cols, inner, alpha):
        self.bshape = bshape
        self.rows = rows
        self.cols = cols
        self.inner = inner
        self.alpha = float(alpha)

    def execute(self, a, b):
        self.a = a
        self.b = b
        return jt.code(
            (*self.bshape, self.rows, self.cols), a.dtype, [a, b],
            data={"alpha": self.alpha},
            cuda_header=_SMALL_COL_TA_HEADER,
            cuda_src=_small_col_ta_fwd_src(self.cols, self.inner),
            backend="cuda",
        )

    def grad(self, dout):
        a, b = self.a, self.b
        if not dout._storage_is_contiguous():
            dout = dout.contiguous()
        da = None
        if not a.is_stop_grad():
            da = jt.code(
                a.shape, a.dtype, [dout, b],
                data={"alpha": self.alpha},
                cuda_header=_SMALL_COL_TA_HEADER,
                cuda_src=_small_col_ta_bwd_da_src(self.cols, self.inner),
                backend="cuda",
            )
        db = None
        if not b.is_stop_grad():
            db = jt.code(
                b.shape, b.dtype, [a, dout],
                data={"alpha": self.alpha},
                cuda_header=_SMALL_COL_TA_HEADER,
                cuda_src=_small_col_ta_bwd_db_src(self.cols, self.inner),
                backend="cuda",
            )
        return da, db


def small_col_batched_matmul(a, b, trans_a=False, trans_b=False, alpha=1.0):
    if (not trans_a or trans_b or a.ndim < 3 or a.ndim != b.ndim
            or a.placement_backend != 1 or b.placement_backend != 1
            or a.device_id != b.device_id
            or _dtype_name(a.dtype) != "float32" or _dtype_name(b.dtype) != "float32"
            or (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)):
        return None
    if not (a._storage_is_contiguous() and b._storage_is_contiguous()):
        return None
    bshape = tuple(int(s) for s in a.shape[:-2])
    if bshape != tuple(int(s) for s in b.shape[:-2]):
        return None
    batches = prod(bshape)
    inner, rows = int(a.shape[-2]), int(a.shape[-1])
    b_inner, cols = int(b.shape[-2]), int(b.shape[-1])
    if (inner != b_inner or batches < 8 or batches > 65535
            or rows < 32 or not (16 <= inner <= 128) or not (1 <= cols <= 8)):
        return None
    if jt.flags.no_grad or (a.is_stop_grad() and b.is_stop_grad()):
        return jt.code(
            (*bshape, rows, cols), a.dtype, [a, b],
            data={"alpha": float(alpha)},
            cuda_header=_SMALL_COL_TA_HEADER,
            cuda_src=_small_col_ta_fwd_src(cols, inner),
            backend="cuda",
        ).stop_grad()
    return _SmallColTransABatchedMatmulFn(bshape, rows, cols, inner, alpha)(a, b)


# ---------------------------------------------------------------------------
# Tiny-K/N 2D FP32 matmul (M >= 1024, 1 <= K <= 8, 1 <= N <= 8)
# E.g. 3D point cloud / Gaussian coordinate transforms (16384, 3) @ (3, 3)
# ---------------------------------------------------------------------------

_TINY_2D_HEADER = r"""
template<int Cols, int Inner, bool TransB>
__global__ static void tiny_2d_matmul_kernel(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c,
        int64_t rows) {
    __shared__ float sb[Inner * Cols];
    if (threadIdx.x < Inner * Cols) {
        const int k = threadIdx.x / Cols;
        const int j = threadIdx.x - k * Cols;
        sb[threadIdx.x] = TransB ? b[j * Inner + k] : b[k * Cols + j];
    }
    __syncthreads();
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* ap = a + row * Inner;
    float a_row[Inner];
    #pragma unroll
    for (int k = 0; k < Inner; ++k) a_row[k] = ap[k];
    float* cp = c + row * Cols;
    #pragma unroll
    for (int j = 0; j < Cols; ++j) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < Inner; ++k) {
            acc = __fmaf_rn(a_row[k], sb[k * Cols + j], acc);
        }
        cp[j] = acc;
    }
}
"""


@lru_cache(maxsize=64)
def _tiny_2d_src(cols, inner, trans_b):
    tb = "true" if trans_b else "false"
    return f"""
    const int64_t rows = in0->num / {inner};
    if (rows > 0) {{
        constexpr int threads = 256;
        const int blocks = (int)((rows + threads - 1) / threads);
        tiny_2d_matmul_kernel<{cols}, {inner}, {tb}><<<blocks, threads>>>(in0_p, in1_p, out0_p, rows);
        CHECK(0 == cudaGetLastError());
    }}
    """


class _Tiny2DMatmulFn(jt.Function):
    def __init__(self, trans_b, out_shape, cols, inner):
        self.trans_b = bool(trans_b)
        self.out_shape = out_shape
        self.cols = cols
        self.inner = inner

    def execute(self, a, b):
        self.a = a
        self.b = b
        return jt.code(
            self.out_shape, a.dtype, [a, b],
            cuda_header=_TINY_2D_HEADER,
            cuda_src=_tiny_2d_src(self.cols, self.inner, self.trans_b),
            backend="cuda",
        )

    def grad(self, dout):
        a, b = self.a, self.b
        if not dout._storage_is_contiguous():
            dout = dout.contiguous()
        da = None
        if not a.is_stop_grad():
            da = tiny_2d_matmul(dout, b, False, not self.trans_b)
            if da is None:
                da = jt.nn.functional.matrix._cublas_matmul(dout, b, False, not self.trans_b)
        db = None
        if not b.is_stop_grad():
            a2 = a if a.ndim == 2 else a.reshape(-1, self.inner)
            d2 = dout if dout.ndim == 2 else dout.reshape(-1, self.cols)
            if self.trans_b:
                db = jt.nn.functional.matrix._cublas_matmul(d2, a2, True, False)
            else:
                db = jt.nn.functional.matrix._cublas_matmul(a2, d2, True, False)
        return da, db


def tiny_2d_matmul(a, b, trans_a=False, trans_b=False):
    if (trans_a or a.ndim < 2 or b.ndim != 2
            or a.placement_backend != 1 or b.placement_backend != 1
            or a.device_id != b.device_id
            or _dtype_name(a.dtype) != "float32" or _dtype_name(b.dtype) != "float32"
            or (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)):
        return None
    if not (a._storage_is_contiguous() and b._storage_is_contiguous()):
        return None
    inner = int(a.shape[-1])
    b_inner = int(b.shape[1]) if trans_b else int(b.shape[0])
    cols = int(b.shape[0]) if trans_b else int(b.shape[1])
    if inner != b_inner or not (1 <= inner <= 8) or not (1 <= cols <= 8):
        return None
    rows = prod(int(s) for s in a.shape[:-1])
    if rows < 1024:
        return None
    out_shape = (*a.shape[:-1], cols)
    if jt.flags.no_grad or (a.is_stop_grad() and b.is_stop_grad()):
        return jt.code(
            out_shape, a.dtype, [a, b],
            cuda_header=_TINY_2D_HEADER,
            cuda_src=_tiny_2d_src(cols, inner, trans_b),
            backend="cuda",
        ).stop_grad()
    return _Tiny2DMatmulFn(trans_b, out_shape, cols, inner)(a, b)
