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


# Lightweight registries of pending 3D FP32 batched matmuls so downstream
# relative-position gather+masked-softmax kernels can fuse A @ B^T + gather
# (or plain A @ B) without materializing intermediate (BH, L, S) score matrices.
_PENDING_BMM_NT = {}
_PENDING_BMM_NN = {}
_PENDING_BMM_MAX = 16


def _record_pending_bmm(table, out, a, b):
    if len(table) >= _PENDING_BMM_MAX:
        stale = [k for k, v in table.items() if v[3].is_finished or v[4].is_finished]
        for k in stale:
            table.pop(k, None)
        while len(table) >= _PENDING_BMM_MAX:
            table.pop(next(iter(table)))
    key = out.var_ptr
    table[key] = (
        out._saved_storage_version(),
        a._saved_storage_version(),
        b._saved_storage_version(),
        a,
        b,
    )


def _unwrap_tape_bmm_nt(var):
    """Unwrap a ``tape(cublas_batched_matmul, tapes(a, contiguous(transpose(b))))`` wrapper."""
    if var.is_finished or var._producer_op() != "tape":
        return None
    ins = var._inputs()
    if len(ins) < 1:
        return None
    inner = ins[0]
    entry = _PENDING_BMM_NT.get(inner.var_ptr)
    if entry is None:
        return None
    ver, ver_a, ver_b, a_fwd, b_fwd = entry
    if (inner._saved_storage_version() != ver
            or a_fwd._saved_storage_version() != ver_a
            or b_fwd._saved_storage_version() != ver_b):
        return None
    if inner._producer_op() not in ("cublas_batched_matmul", "code", "tape"):
        return None
    a_out, b_out = a_fwd, b_fwd
    # If _cublas_matmul_frontend wrapped `b` in a zero-copy getitem when peeling
    # `.transpose(-1, -2)`, recover the original contiguous `b` verified via tapes.
    if (not b_fwd.is_finished and b_fwd._producer_op() == "getitem"
            and len(b_fwd._inputs()) == 1 and len(ins) >= 2
            and not ins[1].is_finished and ins[1]._producer_op() == "tapes"):
        t_ins = ins[1]._inputs()
        if len(t_ins) == 2 and t_ins[0].var_ptr == a_fwd.var_ptr:
            bt = t_ins[1]
            if not bt.is_finished and bt._producer_op() in ("contiguous", "clone") and len(bt._inputs()) == 1:
                bt = bt._inputs()[0]
            if not bt.is_finished and bt._producer_op() == "transpose" and len(bt._inputs()) == 1:
                b_cand = bt._inputs()[0]
                if (b_cand.var_ptr == b_fwd._inputs()[0].var_ptr
                        and tuple(int(d) for d in b_cand.shape) == tuple(int(d) for d in b_fwd.shape)):
                    b_out = b_cand
    return a_out, b_out


def lookup_pending_bmm_nt(var):
    """Return ``(a, b)`` if ``var`` is a live pending ``a @ b^T`` (alpha=1) BMM."""
    if not _PENDING_BMM_NT or var.is_finished:
        return None
    entry = _PENDING_BMM_NT.get(var.var_ptr)
    if entry is None:
        return _unwrap_tape_bmm_nt(var)
    ver, ver_a, ver_b, a, b = entry
    if (var._saved_storage_version() != ver
            or a._saved_storage_version() != ver_a
            or b._saved_storage_version() != ver_b):
        return None
    if var._producer_op() not in ("cublas_batched_matmul", "code", "tape"):
        return None
    return a, b


def lookup_pending_bmm_nn(var):
    """Return ``(a, b)`` if ``var`` is a live pending ``a @ b`` (alpha=1) BMM."""
    if not _PENDING_BMM_NN or var.is_finished:
        return None
    entry = _PENDING_BMM_NN.get(var.var_ptr)
    if entry is None and var._producer_op() == "tape":
        ins = var._inputs()
        if len(ins) >= 1 and not ins[0].is_finished:
            inner = ins[0]
            entry = _PENDING_BMM_NN.get(inner.var_ptr)
            if entry is not None:
                ver, ver_a, ver_b, a, b = entry
                if (inner._saved_storage_version() == ver
                        and a._saved_storage_version() == ver_a
                        and b._saved_storage_version() == ver_b
                        and inner._producer_op() in ("cublas_batched_matmul", "code", "tape")):
                    return a, b
        return None
    if entry is None:
        return None
    ver, ver_a, ver_b, a, b = entry
    if (var._saved_storage_version() != ver
            or a._saved_storage_version() != ver_a
            or b._saved_storage_version() != ver_b):
        return None
    if var._producer_op() not in ("cublas_batched_matmul", "code", "tape"):
        return None
    return a, b


# ---------------------------------------------------------------------------
# Medium-small FP32 batched matmul (16 <= M, N, K <= 96, B >= 16) — fwd & bwd
# Avoids cuBLAS 128x128 tile underutilization on small-batch attention BMMs.
# ---------------------------------------------------------------------------

_MEDIUM_BMM_HEADER = r"""
template<bool TransA, bool TransB>
__global__ void __launch_bounds__(128, 4) medium_batched_product(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c,
        int rows,
        int cols,
        int inner,
        float alpha) {
    constexpr int TM = 16;
    constexpr int TN = 32;
    constexpr int TK = 32;
    __shared__ float sa[TM][TK + 1];
    __shared__ float sb[TK][TN + 1];

    const int batch = blockIdx.z;
    const int m0 = blockIdx.y * TM;
    const int n0 = blockIdx.x * TN;
    const int tid = threadIdx.x;
    const int ty = tid >> 5;   // 0..3 (4 warps, each handles 4 rows)
    const int tx = tid & 31;   // 0..31 (32 cols)

    const float* ap = a + (int64_t)batch * (int64_t)rows * inner;
    const float* bp = b + (int64_t)batch * (int64_t)inner * cols;
    float* cp = c + (int64_t)batch * (int64_t)rows * cols;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k0 = 0; k0 < inner; k0 += TK) {
        // Load A tile [TM][TK] = 512 elements with 128 threads (4 each)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128;
            const int r = idx >> 5;
            const int k = idx & 31;
            const int gm = m0 + r;
            const int gk = k0 + k;
            float val = 0.0f;
            if (gm < rows && gk < inner) {
                val = TransA ? ap[(int64_t)gk * rows + gm] : ap[(int64_t)gm * inner + gk];
            }
            sa[r][k] = val;
        }
        // Load B tile [TK][TN] = 1024 elements with 128 threads (8 each)
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int idx = tid + s * 128;
            const int k = idx >> 5;
            const int n = idx & 31;
            const int gk = k0 + k;
            const int gn = n0 + n;
            float val = 0.0f;
            if (gk < inner && gn < cols) {
                val = TransB ? bp[(int64_t)gn * inner + gk] : bp[(int64_t)gk * cols + gn];
            }
            sb[k][n] = val;
        }
        __syncthreads();
        const int r0 = ty * 4;
        #pragma unroll
        for (int k = 0; k < TK; ++k) {
            const float bv = sb[k][tx];
            acc0 = __fmaf_rn(sa[r0 + 0][k], bv, acc0);
            acc1 = __fmaf_rn(sa[r0 + 1][k], bv, acc1);
            acc2 = __fmaf_rn(sa[r0 + 2][k], bv, acc2);
            acc3 = __fmaf_rn(sa[r0 + 3][k], bv, acc3);
        }
        __syncthreads();
    }
    const int gn = n0 + tx;
    if (gn < cols) {
        const int r0 = m0 + ty * 4;
        if (alpha == 1.0f) {
            if (r0 + 0 < rows) cp[(int64_t)(r0 + 0) * cols + gn] = acc0;
            if (r0 + 1 < rows) cp[(int64_t)(r0 + 1) * cols + gn] = acc1;
            if (r0 + 2 < rows) cp[(int64_t)(r0 + 2) * cols + gn] = acc2;
            if (r0 + 3 < rows) cp[(int64_t)(r0 + 3) * cols + gn] = acc3;
        } else {
            if (r0 + 0 < rows) cp[(int64_t)(r0 + 0) * cols + gn] = acc0 * alpha;
            if (r0 + 1 < rows) cp[(int64_t)(r0 + 1) * cols + gn] = acc1 * alpha;
            if (r0 + 2 < rows) cp[(int64_t)(r0 + 2) * cols + gn] = acc2 * alpha;
            if (r0 + 3 < rows) cp[(int64_t)(r0 + 3) * cols + gn] = acc3 * alpha;
        }
    }
}
"""


@lru_cache(maxsize=16)
def _medium_bmm_src(trans_a, trans_b):
    ta = "true" if trans_a else "false"
    tb = "true" if trans_b else "false"
    return f"""
    const int rows = (int)data.at("rows");
    const int cols = (int)data.at("cols");
    const int inner = (int)data.at("inner");
    const int batches = (int)data.at("batches");
    const float alpha_val = (float)data.at("alpha");
    if (batches > 0 && rows > 0 && cols > 0 && inner > 0) {{
        const dim3 grid((cols + 31) / 32, (rows + 15) / 16, batches);
        medium_batched_product<{ta}, {tb}><<<grid, 128>>>(
            in0_p, in1_p, out0_p, rows, cols, inner, alpha_val);
        CHECK(0 == cudaGetLastError());
    }}
    """


def _check_medium_bmm_shapes(a, b, trans_a, trans_b):
    if (a.ndim < 3 or a.ndim != b.ndim
            or a.placement_backend != 1 or b.placement_backend != 1
            or a.device_id != b.device_id
            or _dtype_name(a.dtype) != "float32" or _dtype_name(b.dtype) != "float32"
            or (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)
            or jt.core.float32_precision_state()[0] != "highest"):
        return None
    if not (a._storage_is_contiguous() and b._storage_is_contiguous()):
        return None
    a_bshape = tuple(int(s) for s in a.shape[:-2])
    b_bshape = tuple(int(s) for s in b.shape[:-2])
    if a_bshape != b_bshape:
        return None
    batches = prod(a_bshape)
    if not (16 <= batches <= 65535):
        return None
    a_r, a_c = int(a.shape[-2]), int(a.shape[-1])
    b_r, b_c = int(b.shape[-2]), int(b.shape[-1])
    rows = a_c if trans_a else a_r
    inner = a_r if trans_a else a_c
    b_inner = b_c if trans_b else b_r
    cols = b_r if trans_b else b_c
    if inner != b_inner:
        return None
    if not (16 <= rows <= 96 and 16 <= cols <= 96 and 16 <= inner <= 96):
        return None
    return a_bshape, rows, cols, inner


def _medium_bmm_launch(a, b, out_bshape, rows, cols, inner, trans_a, trans_b, alpha):
    batches = prod(out_bshape)
    return jt.code(
        (*out_bshape, rows, cols), a.dtype, [a, b],
        data={"rows": int(rows), "cols": int(cols), "inner": int(inner),
              "batches": int(batches), "alpha": float(alpha)},
        cuda_header=_MEDIUM_BMM_HEADER,
        cuda_src=_medium_bmm_src(bool(trans_a), bool(trans_b)),
        backend="cuda",
    )


class _TinyBatchedMatmulFn(jt.Function):
    def __init__(self, trans_a, trans_b, alpha, bcast_a, bcast_b, a_shape, b_shape, out_bshape, rows, cols, inner, medium=False):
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
        self.medium = bool(medium)

    def execute(self, a, b):
        self.a = a
        self.b = b
        if self.medium:
            return _medium_bmm_launch(
                a, b, self.out_bshape, self.rows, self.cols, self.inner,
                self.trans_a, self.trans_b, self.alpha,
            )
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
    if meta is not None:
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
    med = _check_medium_bmm_shapes(a, b, trans_a, trans_b)
    if med is not None:
        out_bshape, rows, cols, inner = med
        if jt.flags.no_grad or (a.is_stop_grad() and b.is_stop_grad()):
            out = _medium_bmm_launch(
                a, b, out_bshape, rows, cols, inner, trans_a, trans_b, alpha,
            ).stop_grad()
        else:
            out = _TinyBatchedMatmulFn(
                trans_a, trans_b, alpha, False, False,
                tuple(int(s) for s in a.shape), tuple(int(s) for s in b.shape),
                out_bshape, rows, cols, inner, medium=True,
            )(a, b)
        if alpha == 1.0 and len(out_bshape) == 1:
            if not trans_a and not trans_b:
                _record_pending_bmm(_PENDING_BMM_NN, out, a, b)
            elif not trans_a and trans_b:
                _record_pending_bmm(_PENDING_BMM_NT, out, a, b)
        return out
    # Record pending 3D FP32 `a @ b^T` or `a @ b` (alpha=1) cuBLAS BMMs so
    # downstream gather + masked-softmax can fuse the dot products and avoid
    # materializing wide (BH, L, S) intermediate score tables.
    if (not trans_a and alpha == 1.0
            and a.ndim == 3 and b.ndim == 3
            and a.placement_backend == 1 and b.placement_backend == 1
            and a.device_id == b.device_id
            and _dtype_name(a.dtype) == "float32" and _dtype_name(b.dtype) == "float32"
            and a._storage_is_contiguous() and b._storage_is_contiguous()
            and int(a.shape[0]) == int(b.shape[0])
            and not (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)):
        inner_dim = int(a.shape[2])
        b_match = (int(b.shape[2]) == inner_dim) if trans_b else (int(b.shape[1]) == inner_dim)
        b_outer = int(b.shape[1]) if trans_b else int(b.shape[2])
        if (b_match and 16 <= inner_dim <= 128
                and 1 <= int(a.shape[1]) <= 512 and 1 <= b_outer <= 2048):
            out = jt.core._cublas_matmul_matching_batch(a, b, False, trans_b, 1.0)
            if out is None:
                from jittor._runtime.backend_libraries import get_library_ops
                out = get_library_ops("cublas").cublas_batched_matmul(a, b, False, trans_b)
            _record_pending_bmm(_PENDING_BMM_NT if trans_b else _PENDING_BMM_NN, out, a, b)
            return out
    return None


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


# --------------------------------------------------------------------------
# Strided-batched GEMM for slice-grouped 2D matmuls (e.g. stacked weights)
# --------------------------------------------------------------------------

_STRIDED_BATCHED_LT_TYPES = {
    "float32": ("CUDA_R_32F", "float"),
    "float16": ("CUDA_R_16F", "half"),
    "bfloat16": ("CUDA_R_16BF", "__nv_bfloat16"),
}

_STACK_AXIS0_HEADER = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

template <typename T, int N>
struct JtStackSlicePtrs {
    const T* p[N];
};

template <typename T, int N>
__global__ __launch_bounds__(256) static void jt_stack_axis0_vec16(
        JtStackSlicePtrs<T, N> sp, T* __restrict__ out, long long slice_nvec) {
    const int e = (int)blockIdx.y;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(out) + (long long)e * slice_nvec;
    const T* src_raw = sp.p[e];
    if (!src_raw) {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (long long i = idx; i < slice_nvec; i += stride) dst[i] = zero;
        return;
    }
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(src_raw);
    for (long long i = idx; i < slice_nvec; i += stride) dst[i] = src[i];
}

template <typename T, int N>
__global__ __launch_bounds__(256) static void jt_stack_axis0_scalar(
        JtStackSlicePtrs<T, N> sp, T* __restrict__ out, long long slice_n) {
    const int e = (int)blockIdx.y;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    T* __restrict__ dst = out + (long long)e * slice_n;
    const T* src = sp.p[e];
    if (!src) {
        for (long long i = idx; i < slice_n; i += stride) dst[i] = T(0);
        return;
    }
    for (long long i = idx; i < slice_n; i += stride) dst[i] = src[i];
}

template <typename T, int N>
__global__ __launch_bounds__(256) static void jt_rowscale_stack_axis0_vec16(
        const T* __restrict__ base, JtStackSlicePtrs<T, N> scales,
        T* __restrict__ out, int rows, int cols_vec) {
    constexpr int VEC = 16 / sizeof(T);
    const int e = (int)blockIdx.y;
    const int r = (int)blockIdx.x;
    const float s = static_cast<float>(scales.p[e][r]);
    const long long row_off = (long long)r * cols_vec;
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(out) + ((long long)e * rows + r) * cols_vec;
    if (s == 0.0f) {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (int c = threadIdx.x; c < cols_vec; c += blockDim.x) {
            dst[c] = zero;
        }
        return;
    }
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(base) + row_off;
    for (int c = threadIdx.x; c < cols_vec; c += blockDim.x) {
        uint4 v = src[c];
        T* ve = reinterpret_cast<T*>(&v);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            ve[k] = static_cast<T>(static_cast<float>(ve[k]) * s);
        }
        dst[c] = v;
    }
}

template <typename T, int N>
__global__ __launch_bounds__(256) static void jt_rowscale_stack_axis0_scalar(
        const T* __restrict__ base, JtStackSlicePtrs<T, N> scales,
        T* __restrict__ out, int rows, int cols) {
    const int e = (int)blockIdx.y;
    const long long total = (long long)rows * cols;
    const long long idx0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    T* __restrict__ dst = out + (long long)e * total;
    const T* __restrict__ sc = scales.p[e];
    for (long long idx = idx0; idx < total; idx += stride) {
        const int r = (int)(idx / cols);
        dst[idx] = static_cast<T>(static_cast<float>(base[idx]) * static_cast<float>(sc[r]));
    }
}
"""


@lru_cache(maxsize=256)
def _strided_batched_gemm_source(batch, m, n, k, trans_a, trans_b,
                                 stride_a, stride_b, stride_c, dtype,
                                 capture_tuning, alpha_val=1.0,
                                 device_alpha=False):
    ct, _ = _STRIDED_BATCHED_LT_TYPES[dtype]
    m_col, n_col, k_col = n, m, k
    ta = "CUBLAS_OP_T" if trans_b else "CUBLAS_OP_N"
    tb = "CUBLAS_OP_T" if trans_a else "CUBLAS_OP_N"
    a_rows = k if trans_b else n
    a_cols = n if trans_b else k
    b_rows = m if trans_a else k
    b_cols = k if trans_a else m
    lda, ldb, ldc = a_rows, b_rows, m_col
    half_safe = dtype in ("bfloat16", "float16")
    workspace = (32 << 20) if capture_tuning else (4 << 20)
    candidates = 32 if capture_tuning else 8
    reduction_policy = ("""
        const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                   &reduction, sizeof(reduction)) == CUBLAS_STATUS_SUCCESS);
    """ if half_safe else "")
    align_hint = ("""
        if (((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)
              | reinterpret_cast<uintptr_t>(out0_p)) & 15u) == 0) {
            const uint32_t min_align = 16;
            for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
                cublasLtMatmulPreferenceSetAttribute(pref, attr, &min_align, sizeof(min_align));
            }
        }
    """ if (half_safe and (k % 8) == 0 and (n % 8) == 0 and (m % 8) == 0) else "")
    algo_plans = (f"""
        const size_t small_ws = 1 << 20;
        if (small_ws < wsize) {{
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &small_ws, sizeof(small_ws));
            int nf2 = 0;
            if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref,
                                               {candidates}, tmp, &nf2) == CUBLAS_STATUS_SUCCESS) {{
                for (int i = 0; i < nf2; ++i)
                    jt_lt_add_candidate(candidates, tmp[i], false, small_ws);
            }}
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsize, sizeof(wsize));
        }}
        {{
            const uint32_t red_none = CUBLASLT_REDUCTION_SCHEME_NONE;
            if (cublasLtMatmulPreferenceSetAttribute(pref,
                    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_none, sizeof(red_none))
                    == CUBLAS_STATUS_SUCCESS) {{
                int nf3 = 0;
                if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref,
                                                   {candidates}, tmp, &nf3) == CUBLAS_STATUS_SUCCESS) {{
                    for (int i = 0; i < nf3; ++i)
                        jt_lt_add_candidate(candidates, tmp[i], false, wsize);
                }}
                const uint32_t red_ct = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                cublasLtMatmulPreferenceSetAttribute(pref,
                    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_ct, sizeof(red_ct));
            }}
        }}
        jt_lt_check_algo_plans(lt, op, {ct}, la, lb, lc, candidates, wsize, {4 if k_col >= max(m_col, n_col) else 2}, true);
    """ if (half_safe and capture_tuning) else "")
    pm_setup = (
        "cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;\n"
        "        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));"
        if device_alpha else ""
    )
    alpha_arg = "in2_p" if device_alpha else "&alpha"
    beta_arg = "in3_p" if device_alpha else "&beta"
    ex_enter = "cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);" if device_alpha else ""
    ex_exit = "cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);" if device_alpha else ""
    return f"""
    const int batch = {batch}, m_col = {m_col}, n_col = {n_col}, k_col = {k_col};
    const int64_t stride_a = {stride_b}LL, stride_b = {stride_a}LL, stride_c = {stride_c}LL;
    const float alpha = {repr(float(alpha_val))}f, beta = 0.0f;
    cublasLtHandle_t lt = jt_lt_handle();
    int tier = {"jittor::float32_matmul_tier()" if dtype == "float32" else "0"};
    cublasComputeType_t compute = tier == jittor::F32_HIGH ? CUBLAS_COMPUTE_32F_FAST_TF32
        : tier == jittor::F32_MEDIUM ? CUBLAS_COMPUTE_32F_FAST_16BF : CUBLAS_COMPUTE_32F;
    int slot = tier < 0 || tier > 2 ? 0 : tier;
    static cublasLtMatmulDesc_t ops[3] = {{}};
    if (!ops[slot]) {{
        cublasLtMatmulDescCreate(&ops[slot], compute, CUDA_R_32F);
        cublasOperation_t ta_v = {ta}, tb_v = {tb};
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta_v, sizeof(ta_v));
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb_v, sizeof(tb_v));
        {pm_setup}
    }}
    cublasLtMatmulDesc_t op = ops[slot];
    static cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    if (!la) {{
        cublasLtMatrixLayoutCreate(&la, {ct}, {a_rows}, {a_cols}, {lda});
        cublasLtMatrixLayoutCreate(&lb, {ct}, {b_rows}, {b_cols}, {ldb});
        cublasLtMatrixLayoutCreate(&lc, {ct}, m_col, n_col, {ldc});
        cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
        cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
        cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c));
    }}
    static JtLtChoice choices[3];
    JtLtChoice& choice = choices[slot];
    if (!choice.ready && jt_lt_can_tune()) {{
        JtLtWorkspace probe({workspace});
        void* ws = probe.ptr;
        size_t wsize = ws ? (size_t){workspace} : 0;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsize, sizeof(wsize));
        {reduction_policy}
        {align_hint}
        std::vector<JtLtCandidate> candidates;
        cublasLtMatmulHeuristicResult_t tmp[{candidates}];
        int nfound = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref,
                                           {candidates}, tmp, &nfound) == CUBLAS_STATUS_SUCCESS) {{
            for (int i = 0; i < nfound; ++i)
                jt_lt_add_candidate(candidates, tmp[i], false, wsize);
        }}
        {algo_plans}
        cublasHandle_t h = jittor::cublas_bind_stream();
        size_t selected = jt_lt_tune(candidates.size() + 1, [&](size_t index) {{
            if (index == candidates.size()) {{
                {ex_enter}
                cublasStatus_t st = cublasGemmStridedBatchedEx(
                    h, {ta}, {tb}, m_col, n_col, k_col, {alpha_arg},
                    in1_p, {ct}, {lda}, stride_a,
                    in0_p, {ct}, {ldb}, stride_b,
                    {beta_arg}, out0_p, {ct}, {ldc}, stride_c,
                    batch, compute, CUBLAS_GEMM_DEFAULT);
                {ex_exit}
                return st;
            }}
            const auto& cand = candidates[index];
            return cublasLtMatmul(lt, op, {alpha_arg}, in1_p, la, in0_p, lb,
                                  {beta_arg}, out0_p, lc, out0_p, lc,
                                  &cand.result.algo, ws, cand.result.workspaceSize,
                                  cudaStreamPerThread);
        }});
        if (selected < candidates.size()) {{
            choice.algo = candidates[selected].result.algo;
            choice.workspace = candidates[selected].result.workspaceSize;
            choice.usable = true;
        }}
        choice.ready = true;
        cublasLtMatmulPreferenceDestroy(pref);
    }}
    if (choice.usable) {{
        JtLtWorkspace workspace(choice.workspace);
        CHECK(cublasLtMatmul(lt, op, {alpha_arg}, in1_p, la, in0_p, lb,
                             {beta_arg}, out0_p, lc, out0_p, lc,
                             &choice.algo, workspace.ptr,
                             workspace.ptr ? choice.workspace : 0,
                             cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS);
    }} else {{
        cublasHandle_t h = jittor::cublas_bind_stream();
        {ex_enter}
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            h, {ta}, {tb}, m_col, n_col, k_col, {alpha_arg},
            in1_p, {ct}, {lda}, stride_a,
            in0_p, {ct}, {ldb}, stride_b,
            {beta_arg}, out0_p, {ct}, {ldc}, stride_c,
            batch, compute, CUBLAS_GEMM_DEFAULT);
        {ex_exit}
        CHECK(st == CUBLAS_STATUS_SUCCESS);
    }}
    """


_BMM_ZERO_CACHE = {}


def _get_bmm_zero_f32(ref_var):
    dev = ref_var.device_id
    if dev < 0:
        dev = 0
    z = _BMM_ZERO_CACHE.get(dev)
    if z is None:
        import numpy as _np
        from jittor._core.var import device_scope_like
        with device_scope_like(ref_var, prefer_reference=True):
            z = jt.ops.array(_np.zeros((1,), dtype=_np.float32)).stop_grad()
        if z.placement_backend != 1 or z.device_id != dev:
            z = z.to_device(dev).stop_grad()
        z.sync()
        _BMM_ZERO_CACHE[dev] = z
    return z


def _strided_batched_gemm_cuda(a, b, batch, m, n, k, trans_a, trans_b,
                               stride_a, stride_b, stride_c, out_shape,
                               alpha=1.0, alpha_var=None):
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import (
        _BIASLESS_HEADER,
        _capture_tuning,
    )
    dtype = _dtype_name(a.dtype)
    cap_tune = bool(_capture_tuning(dtype)) or (dtype == "float32" and jt.flags.keep_graph == 2)
    dev_alpha = alpha_var is not None
    src = _strided_batched_gemm_source(
        batch, m, n, k, trans_a, trans_b,
        stride_a, stride_b, stride_c, dtype,
        capture_tuning=cap_tune,
        alpha_val=float(alpha),
        device_alpha=dev_alpha,
    )
    inputs = [a, b, alpha_var, _get_bmm_zero_f32(a)] if dev_alpha else [a, b]
    out = jt.code(out_shape, dtype, inputs,
                  cuda_header=_BIASLESS_HEADER, cuda_src=src, backend="cuda")
    if jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import _remember_pure_code
        out = _remember_pure_code(out)
    return out


def try_scaled_or_tuned_bmm_cuda(a, b):
    """Fold scalar div/mul on 3D FP32 CUDA bmm operands into GEMM alpha and tune during capture."""
    if (not jt.flags.no_grad or (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)
            or not jt.flags.use_cuda
            or a.ndim != 3 or b.ndim != 3
            or a.placement_backend != 1 or b.placement_backend != 1
            or a.device_id != b.device_id
            or _dtype_name(a.dtype) != "float32" or _dtype_name(b.dtype) != "float32"):
        return None
    from jittor.backends.cuda.kernels.indexing.gather_cuda import (
        _try_eval_const_scalar,
        _unwrap_device_f32_scalar,
    )
    dev = a.device_id

    def _unwrap_scaled(t):
        if t.is_finished:
            return t, 1.0, None, False
        op = t._producer_op()
        if op not in ("binary.divide", "binary.multiply"):
            return t, 1.0, None, False
        ins = t._inputs()
        if len(ins) != 2:
            return t, 1.0, None, False
        s_r = _try_eval_const_scalar(ins[1])
        if s_r is not None:
            if op == "binary.divide":
                if s_r == 0.0:
                    return t, 1.0, None, False
                return ins[0], 1.0 / s_r, None, True
            return ins[0], s_r, None, True
        if op == "binary.multiply":
            s_l = _try_eval_const_scalar(ins[0])
            if s_l is not None:
                return ins[1], s_l, None, True
        dv_r = _unwrap_device_f32_scalar(ins[1], dev)
        if dv_r is not None:
            return ins[0], 1.0, (dv_r, op == "binary.divide"), True
        if op == "binary.multiply":
            dv_l = _unwrap_device_f32_scalar(ins[0], dev)
            if dv_l is not None:
                return ins[1], 1.0, (dv_l, False), True
        return t, 1.0, None, False

    a_raw, alpha_a, dev_a, scaled_a = _unwrap_scaled(a)
    b_raw, alpha_b, dev_b, scaled_b = _unwrap_scaled(b)
    has_scale = scaled_a or scaled_b
    in_capture = jt.flags.keep_graph == 2
    if not has_scale and not in_capture:
        return None

    def _untrans(t):
        from jittor.backends.cuda.kernels.indexing.gather_cuda import _unwrap_single_op
        cur = _unwrap_single_op(t, ("clone",))
        fn = getattr(cur, "_is_last2_transpose_view", None)
        if fn is not None and fn():
            base = cur._transpose_view_base()
            if base is not None and base._storage_is_contiguous():
                return base, True
        if not cur.is_finished and cur._producer_op() == "transpose":
            ins = cur._inputs()
            if len(ins) == 1 and ins[0].ndim == 3 and ins[0]._storage_is_contiguous():
                s_in = tuple(int(d) for d in ins[0].shape)
                s_out = tuple(int(d) for d in cur.shape)
                # Verify unambiguous (0, 2, 1) swap when last two dims are distinct.
                if s_in[0] == s_out[0] and s_in[1] == s_out[2] and s_in[2] == s_out[1] and s_in[1] != s_in[2]:
                    return ins[0], True
        if cur._storage_is_contiguous():
            return cur, False
        return None, False

    aa, ta = _untrans(a_raw)
    bb, tb = _untrans(b_raw)
    if aa is None or bb is None:
        return None
    batch = int(a.shape[0])
    if int(b.shape[0]) != batch or batch <= 0:
        return None
    m, k = int(a.shape[1]), int(a.shape[2])
    k2, n = int(b.shape[1]), int(b.shape[2])
    if k != k2 or m <= 0 or n <= 0 or k <= 0:
        return None
    if not has_scale and (batch * m * n * k) < (1 << 20):
        return None
    alpha_var = None
    alpha_host = alpha_a * alpha_b
    if dev_a is not None or dev_b is not None:
        from jittor._core.var import device_scope_like
        with device_scope_like(a, prefer_reference=True):
            acc = None
            if dev_a is not None:
                va, is_div = dev_a
                acc = va.reciprocal() if is_div else va
            if dev_b is not None:
                vb, is_div = dev_b
                tb_var = vb.reciprocal() if is_div else vb
                acc = tb_var if acc is None else (acc * tb_var)
            if alpha_host != 1.0:
                acc = acc * float(alpha_host)
            alpha_var = acc.reshape(1).stop_grad()
            alpha_host = 1.0
    return _strided_batched_gemm_cuda(
        aa, bb, batch, m, n, k, ta, tb,
        m * k, k * n, m * n, (batch, m, n),
        alpha=alpha_host,
        alpha_var=alpha_var,
    ).stop_grad()


@lru_cache(maxsize=64)
def _stack_axis0_src(num_slices, present_mask):
    present_indices = [i for i in range(num_slices) if (present_mask >> i) & 1]
    ptr_inits = []
    in_slot = 0
    for i in range(num_slices):
        if (present_mask >> i) & 1:
            ptr_inits.append(f"sp.p[{i}] = in{in_slot}_p;")
            in_slot += 1
        else:
            ptr_inits.append(f"sp.p[{i}] = nullptr;")
    ptr_setup = "\n        ".join(ptr_inits)
    align_expr = " | ".join(
        ["(size_t)out0_p"] + [f"(size_t)in{k}_p" for k in range(len(present_indices))]
    )
    return f"""
    const long long total_n = out0->num;
    const long long slice_n = total_n / {num_slices};
    if (slice_n > 0) {{
        JtStackSlicePtrs<out0_type, {num_slices}> sp;
        {ptr_setup}
        constexpr int VEC = 16 / sizeof(out0_type);
        if (VEC > 1 && (slice_n % VEC) == 0 && (({align_expr}) & 15u) == 0) {{
            long long slice_nvec = slice_n / VEC;
            int bx = (int)std::min((slice_nvec + 255LL) / 256LL, 65535LL);
            jt_stack_axis0_vec16<out0_type, {num_slices}><<<dim3(bx, {num_slices}), 256>>>(sp, out0_p, slice_nvec);
        }} else {{
            int bx = (int)std::min((slice_n + 255LL) / 256LL, 65535LL);
            jt_stack_axis0_scalar<out0_type, {num_slices}><<<dim3(bx, {num_slices}), 256>>>(sp, out0_p, slice_n);
        }}
        CHECK(0 == cudaGetLastError());
    }}
    """


@lru_cache(maxsize=64)
def _rowscale_stack_axis0_src(num_slices, rows, cols):
    ptr_inits = "\n        ".join(f"sp.p[{i}] = in{i + 1}_p;" for i in range(num_slices))
    return f"""
    JtStackSlicePtrs<out0_type, {num_slices}> sp;
    {ptr_inits}
    const int rows = {rows}, cols = {cols};
    constexpr int VEC = 16 / sizeof(out0_type);
    if (VEC > 1 && (cols % VEC) == 0 && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {{
        const int cols_vec = cols / VEC;
        int threads = (cols_vec <= 128) ? 128 : 256;
        jt_rowscale_stack_axis0_vec16<out0_type, {num_slices}><<<dim3(rows, {num_slices}), threads>>>(
            in0_p, sp, out0_p, rows, cols_vec);
    }} else {{
        const long long total = (long long)rows * cols;
        int bx = (int)std::min((total + 255LL) / 256LL, 65535LL);
        jt_rowscale_stack_axis0_scalar<out0_type, {num_slices}><<<dim3(bx, {num_slices}), 256>>>(
            in0_p, sp, out0_p, rows, cols);
    }}
    CHECK(0 == cudaGetLastError());
    """


def _extract_row_scale_operand(v, rows, dtype):
    """Unwrap broadcast_to / reshape of a contiguous [rows] or [rows, 1] scale tensor."""
    cur = v
    for _ in range(3):
        op = cur._producer_op()
        if op in ("broadcast_to", "reshape"):
            inps = cur._inputs()
            if len(inps) == 1:
                cur = inps[0]
                continue
        break
    if (cur._storage_is_contiguous() and _dtype_name(cur.dtype) == dtype
            and int(cur.numel()) == rows
            and (tuple(int(d) for d in cur.shape) in ((rows,), (rows, 1)))):
        return cur
    return None


def _sm80_bf16_mma_supported():
    if getattr(jt, "has_rocm", False) or getattr(jt, "has_acl", False):
        return False
    archs = tuple(int(a) for a in (getattr(jt.flags, "cuda_archs", ()) or ()))
    return bool(archs) and min(archs) >= 80


_ROW_SPARSE_MMA_HEADER = _STACK_AXIS0_HEADER + r"""
__device__ __forceinline__ void jt_mma_m16n8k16_bf16(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void jt_ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}

__device__ __forceinline__ void jt_ldmatrix_x4_trans(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}

__device__ __forceinline__ void jt_ldmatrix_x2(
        uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
#endif
}

__device__ __forceinline__ void jt_ldmatrix_x2_trans(
        uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
#endif
}

__device__ __forceinline__ void jt_cp_async_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src_gmem));
#endif
}

__device__ __forceinline__ void jt_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void jt_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// Deterministic sorted scan of nonzero row scales per slice e in 0..E-1.
template <typename T, int NumSlices>
__global__ __launch_bounds__(256) static void jt_scan_active_rows_kernel(
        JtStackSlicePtrs<T, NumSlices> scales,
        int* __restrict__ active_rows,
        int* __restrict__ active_count,
        int rows) {
    const int e = (int)blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int warp_counts[8];
    __shared__ int base_offset;
    if (tid == 0) base_offset = 0;
    __syncthreads();

    const T* __restrict__ sc = scales.p[e];
    int* __restrict__ dst = active_rows + (long long)e * rows;
    for (int chunk = 0; chunk < rows; chunk += 256) {
        const int r = chunk + tid;
        const bool nz = (r < rows) && (static_cast<float>(sc[r]) != 0.0f);
        const unsigned mask = __ballot_sync(0xffffffffu, nz);
        const int warp_total = __popc(mask);
        const int lane_rank = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) warp_counts[warp] = warp_total;
        __syncthreads();
        int warp_off = 0;
        if (lane < 8) {
            int c = warp_counts[lane];
            #pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                int v = __shfl_up_sync(0xffu, c, d);
                if (lane >= d) c += v;
            }
            warp_counts[lane] = c;
        }
        __syncthreads();
        if (warp > 0) warp_off = warp_counts[warp - 1];
        if (nz) {
            dst[base_offset + warp_off + lane_rank] = r;
        }
        __syncthreads();
        if (tid == 0) base_offset += warp_counts[7];
        __syncthreads();
    }
    if (tid == 0) active_count[e] = base_offset;
}

template <typename T, int NumSlices>
__global__ __launch_bounds__(256) static void jt_pack_rowscale_vec16_kernel(
        const T* __restrict__ base,
        JtStackSlicePtrs<T, NumSlices> scales,
        const int* __restrict__ active_rows,
        const int* __restrict__ active_count,
        T* __restrict__ packed_out,
        int rows, int cols_vec) {
    constexpr int VEC = 16 / sizeof(T);
    const int e = (int)blockIdx.y;
    const int i = (int)blockIdx.x;
    if (i >= active_count[e]) return;
    const int r = active_rows[(long long)e * rows + i];
    const float s = static_cast<float>(scales.p[e][r]);
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(base) + (long long)r * cols_vec;
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(packed_out) + ((long long)e * rows + i) * cols_vec;
    for (int c = threadIdx.x; c < cols_vec; c += blockDim.x) {
        uint4 v = src[c];
        T* ve = reinterpret_cast<T*>(&v);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            ve[k] = static_cast<T>(static_cast<float>(ve[k]) * s);
        }
        dst[c] = v;
    }
}

template <bool SharedA>
__global__ __launch_bounds__(128) static void jt_indexed_dw_bf16_kernel(
        const __nv_bfloat16* __restrict__ A,
        const __nv_bfloat16* __restrict__ B_packed,
        const int* __restrict__ active_rows,
        const int* __restrict__ active_count,
        __nv_bfloat16* __restrict__ C,
        int M_max, int K, int N) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int STRIDE = 72;
    const int e = (int)blockIdx.z;
    const int k0 = (int)blockIdx.y * BM;
    const int n0 = (int)blockIdx.x * BN;
    const int cnt = active_count[e];

    __nv_bfloat16* C_e = C + (long long)e * K * N;
    if (cnt <= 0) {
        for (int idx = threadIdx.x; idx < BM * (BN / 8); idx += 128) {
            int r = idx >> 3;
            int c8 = idx & 7;
            reinterpret_cast<uint4*>(C_e + (long long)(k0 + r) * N + n0)[c8] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 sA[2][BK][STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sB[2][BK][STRIDE];
    __shared__ int sRows[2][BK];

    const __nv_bfloat16* A_e = SharedA ? A : (A + (long long)e * M_max * K);
    const __nv_bfloat16* B_e = B_packed + (long long)e * M_max * N;
    const int* rows_e = active_rows + (long long)e * M_max;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = warp >> 1;
    const int wx = warp & 1;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    auto load_stage = [&](int stage, int t_base) {
        if (tid < BK) {
            int t = t_base + tid;
            sRows[stage][tid] = (t < cnt) ? rows_e[t] : -1;
        }
        __syncthreads();
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx = tid + step * 128;
            int tr = idx >> 3;
            int col8 = idx & 7;
            int src_r = sRows[stage][tr];
            if (src_r >= 0) {
                jt_cp_async_16(&sA[stage][tr][col8 * 8], A_e + (long long)src_r * K + k0 + col8 * 8);
                jt_cp_async_16(&sB[stage][tr][col8 * 8], B_e + (long long)(t_base + tr) * N + n0 + col8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&sA[stage][tr][col8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sB[stage][tr][col8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        jt_cp_async_commit();
    };

    load_stage(0, 0);
    int stage = 0;
    for (int t_base = 0; t_base < cnt; t_base += BK) {
        int next_t = t_base + BK;
        int next_stage = stage ^ 1;
        if (next_t < cnt) {
            load_stage(next_stage, next_t);
            jt_cp_async_wait<1>();
        } else {
            jt_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < BK; kt += 16) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r_ld = kt + (lane & 15);
                const int c_ld = wy * 32 + mi * 16 + ((lane >> 4) * 8);
                jt_ldmatrix_x4_trans(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                     &sA[stage][r_ld][c_ld]);
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t b0, b1;
                const int r_ld = kt + (lane & 15);
                const int c_ld = wx * 32 + nj * 8;
                jt_ldmatrix_x2_trans(b0, b1, &sB[stage][r_ld][c_ld]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    // ldmatrix.x4.trans places (k0..7, t8..15) in a1 and (k8..15, t0..7) in a2.
                    jt_mma_m16n8k16_bf16(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                         a_reg[mi][0], a_reg[mi][2], a_reg[mi][1], a_reg[mi][3],
                                         b0, b1);
                }
            }
        }
        __syncthreads();
        stage = next_stage;
    }

    const int group = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = k0 + wy * 32 + mi * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c0 = n0 + wx * 32 + nj * 8 + tid4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(C_e + (long long)r0 * N + c0) =
                __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
            *reinterpret_cast<__nv_bfloat162*>(C_e + (long long)r1 * N + c0) =
                __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
        }
    }
}

__global__ __launch_bounds__(128) static void jt_packed_dh_bf16_kernel(
        const __nv_bfloat16* __restrict__ dO_packed,
        const __nv_bfloat16* __restrict__ W,
        const int* __restrict__ active_count,
        __nv_bfloat16* __restrict__ dH_packed,
        int M_max, int K, int N) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int STRIDE = 40;
    const int e = (int)blockIdx.z;
    const int m0 = (int)blockIdx.y * BM;
    const int k0 = (int)blockIdx.x * BN;
    const int cnt = active_count[e];
    if (m0 >= cnt) return;

    __shared__ __align__(16) __nv_bfloat16 sA[2][BM][STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sB[2][BN][STRIDE];

    const __nv_bfloat16* A_e = dO_packed + (long long)e * M_max * N;
    const __nv_bfloat16* W_e = W + (long long)e * K * N;
    __nv_bfloat16* C_e = dH_packed + (long long)e * M_max * K;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = warp >> 1;
    const int wx = warp & 1;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    auto load_stage = [&](int stage, int n_base) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx = tid + step * 128;
            int r = idx >> 2;
            int c8 = idx & 3;
            if (m0 + r < cnt) {
                jt_cp_async_16(&sA[stage][r][c8 * 8], A_e + (long long)(m0 + r) * N + n_base + c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&sA[stage][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
            jt_cp_async_16(&sB[stage][r][c8 * 8], W_e + (long long)(k0 + r) * N + n_base + c8 * 8);
        }
        jt_cp_async_commit();
    };

    load_stage(0, 0);
    int stage = 0;
    for (int n_base = 0; n_base < N; n_base += BK) {
        int next_n = n_base + BK;
        int next_stage = stage ^ 1;
        if (next_n < N) {
            load_stage(next_stage, next_n);
            jt_cp_async_wait<1>();
        } else {
            jt_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kn = 0; kn < BK; kn += 16) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r_ld = wy * 32 + mi * 16 + (lane & 15);
                const int c_ld = kn + ((lane >> 4) * 8);
                jt_ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                               &sA[stage][r_ld][c_ld]);
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t b0, b1;
                const int r_ld = wx * 32 + nj * 8 + (lane & 7);
                const int c_ld = kn + (((lane >> 3) & 1) * 8);
                jt_ldmatrix_x2(b0, b1, &sB[stage][r_ld][c_ld]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    jt_mma_m16n8k16_bf16(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                         b0, b1);
                }
            }
        }
        __syncthreads();
        stage = next_stage;
    }

    const int group = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wy * 32 + mi * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c0 = k0 + wx * 32 + nj * 8 + tid4 * 2;
            if (r0 < cnt)
                *reinterpret_cast<__nv_bfloat162*>(C_e + (long long)r0 * K + c0) =
                    __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
            if (r1 < cnt)
                *reinterpret_cast<__nv_bfloat162*>(C_e + (long long)r1 * K + c0) =
                    __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
        }
    }
}

__global__ __launch_bounds__(256) static void jt_packed_swiglu_bwd_bf16_kernel(
        const __nv_bfloat16* __restrict__ dy_packed,
        const __nv_bfloat16* __restrict__ gate,
        const __nv_bfloat16* __restrict__ up,
        const int* __restrict__ active_rows,
        const int* __restrict__ active_count,
        __nv_bfloat16* __restrict__ dgate_packed,
        __nv_bfloat16* __restrict__ dup_packed,
        int rows, int cols_vec) {
    const int e = (int)blockIdx.y;
    const int i = (int)blockIdx.x;
    if (i >= active_count[e]) return;
    const int r = active_rows[(long long)e * rows + i];
    const long long p_off = ((long long)e * rows + i) * cols_vec;
    const long long s_off = ((long long)e * rows + r) * cols_vec;
    const uint4* __restrict__ dyv = reinterpret_cast<const uint4*>(dy_packed) + p_off;
    const uint4* __restrict__ gv = reinterpret_cast<const uint4*>(gate) + s_off;
    const uint4* __restrict__ uv = reinterpret_cast<const uint4*>(up) + s_off;
    uint4* __restrict__ dgv = reinterpret_cast<uint4*>(dgate_packed) + p_off;
    uint4* __restrict__ duv = reinterpret_cast<uint4*>(dup_packed) + p_off;
    for (int c = threadIdx.x; c < cols_vec; c += blockDim.x) {
        uint4 dy_raw = dyv[c];
        uint4 g_raw = gv[c];
        uint4 u_raw = uv[c];
        uint4 dg_raw, du_raw;
        const __nv_bfloat16* dye = reinterpret_cast<const __nv_bfloat16*>(&dy_raw);
        const __nv_bfloat16* ge = reinterpret_cast<const __nv_bfloat16*>(&g_raw);
        const __nv_bfloat16* ue = reinterpret_cast<const __nv_bfloat16*>(&u_raw);
        __nv_bfloat16* dge = reinterpret_cast<__nv_bfloat16*>(&dg_raw);
        __nv_bfloat16* due = reinterpret_cast<__nv_bfloat16*>(&du_raw);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dy = __bfloat162float(dye[k]);
            float g = __bfloat162float(ge[k]);
            float u = __bfloat162float(ue[k]);
            float sig = __fdividef(1.0f, 1.0f + __expf(-g));
            float s = (g < -88.0f) ? 0.0f : __bfloat162float(__float2bfloat16(g * sig));
            float dsilu = (g < -88.0f) ? 0.0f : (sig * (1.0f + g * (1.0f - sig)));
            float ds = __bfloat162float(__float2bfloat16(dy * u));
            dge[k] = __float2bfloat16(ds * dsilu);
            due[k] = __float2bfloat16(dy * s);
        }
        dgv[c] = dg_raw;
        duv[c] = du_raw;
    }
}

__global__ __launch_bounds__(256) static void jt_scatter_add_active_pair_f32_kernel(
        const __nv_bfloat16* __restrict__ a_packed,
        const __nv_bfloat16* __restrict__ b_packed,
        const int* __restrict__ active_rows,
        const int* __restrict__ active_count,
        float* __restrict__ out_f32,
        int rows, int cols) {
    const int e = (int)blockIdx.y;
    const int i = (int)blockIdx.x;
    if (i >= active_count[e]) return;
    const int r = active_rows[(long long)e * rows + i];
    const long long p_off = ((long long)e * rows + i) * cols;
    const long long d_off = (long long)r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float val = __bfloat162float(a_packed[p_off + c]) + __bfloat162float(b_packed[p_off + c]);
        atomicAdd(out_f32 + d_off + c, val);
    }
}
"""


@lru_cache(maxsize=64)
def _compact_rowscale_src(num_slices, rows, cols):
    ptr_inits = "\n        ".join(f"sp.p[{i}] = in{i + 1}_p;" for i in range(num_slices))
    cols_vec = cols // 8
    threads = 128 if cols_vec <= 128 else 256
    return f"""
    JtStackSlicePtrs<out0_type, {num_slices}> sp;
    {ptr_inits}
    jt_scan_active_rows_kernel<out0_type, {num_slices}><<<{num_slices}, 256>>>(
        sp, out1_p, out2_p, {rows});
    jt_pack_rowscale_vec16_kernel<out0_type, {num_slices}><<<dim3({rows}, {num_slices}), {threads}>>>(
        in0_p, sp, out1_p, out2_p, out0_p, {rows}, {cols_vec});
    CHECK(0 == cudaGetLastError());
    """


def _compact_rowscale_axis0_cuda(base, scales, full_shape):
    E, M, N = full_shape
    return jt.code(
        [full_shape, (E, M), (E,)],
        ["bfloat16", "int32", "int32"],
        [base] + scales,
        cuda_header=_ROW_SPARSE_MMA_HEADER,
        cuda_src=_compact_rowscale_src(E, M, N),
        backend="cuda",
    )


def _indexed_dw_bf16_cuda(a, b_packed, active_rows, active_count, shared_a, E, M, K, N):
    sa = "true" if shared_a else "false"
    src = f"""
    dim3 grid({N // 64}, {K // 64}, {E});
    jt_indexed_dw_bf16_kernel<{sa}><<<grid, 128>>>(
        reinterpret_cast<const __nv_bfloat16*>(in0_p),
        reinterpret_cast<const __nv_bfloat16*>(in1_p),
        in2_p, in3_p,
        reinterpret_cast<__nv_bfloat16*>(out0_p),
        {M}, {K}, {N});
    CHECK(0 == cudaGetLastError());
    """
    return jt.code(
        (E, K, N), "bfloat16", [a, b_packed, active_rows, active_count],
        cuda_header=_ROW_SPARSE_MMA_HEADER, cuda_src=src, backend="cuda",
    )


def _packed_dh_bf16_cuda(do_packed, w, active_count, E, M, K, N):
    src = f"""
    dim3 grid({K // 64}, {(M + 63) // 64}, {E});
    jt_packed_dh_bf16_kernel<<<grid, 128>>>(
        reinterpret_cast<const __nv_bfloat16*>(in0_p),
        reinterpret_cast<const __nv_bfloat16*>(in1_p),
        in2_p,
        reinterpret_cast<__nv_bfloat16*>(out0_p),
        {M}, {K}, {N});
    CHECK(0 == cudaGetLastError());
    """
    return jt.code(
        (E, M, K), "bfloat16", [do_packed, w, active_count],
        cuda_header=_ROW_SPARSE_MMA_HEADER, cuda_src=src, backend="cuda",
    )


def _packed_swiglu_bwd_bf16_cuda(dh_packed, gate, up, active_rows, active_count, E, M, H_dim):
    cols_vec = H_dim // 8
    threads = 128 if cols_vec <= 128 else 256
    src = f"""
    jt_packed_swiglu_bwd_bf16_kernel<<<dim3({M}, {E}), {threads}>>>(
        reinterpret_cast<const __nv_bfloat16*>(in0_p),
        reinterpret_cast<const __nv_bfloat16*>(in1_p),
        reinterpret_cast<const __nv_bfloat16*>(in2_p),
        in3_p, in4_p,
        reinterpret_cast<__nv_bfloat16*>(out0_p),
        reinterpret_cast<__nv_bfloat16*>(out1_p),
        {M}, {cols_vec});
    CHECK(0 == cudaGetLastError());
    """
    return jt.code(
        [(E, M, H_dim), (E, M, H_dim)],
        ["bfloat16", "bfloat16"],
        [dh_packed, gate, up, active_rows, active_count],
        cuda_header=_ROW_SPARSE_MMA_HEADER, cuda_src=src, backend="cuda",
    )


def _scatter_add_active_pair_bf16_cuda(a_packed, b_packed, active_rows, active_count, E, M, D):
    src = f"""
    CHECK(cudaMemsetAsync(out0_p, 0, (size_t){M} * {D} * sizeof(float), cudaStreamPerThread) == cudaSuccess);
    int threads = ({D} <= 256) ? {D} : 256;
    jt_scatter_add_active_pair_f32_kernel<<<dim3({M}, {E}), threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(in0_p),
        reinterpret_cast<const __nv_bfloat16*>(in1_p),
        in2_p, in3_p, out0_p, {M}, {D});
    CHECK(0 == cudaGetLastError());
    """
    acc_f32 = jt.code(
        (M, D), "float32", [a_packed, b_packed, active_rows, active_count],
        cuda_header=_ROW_SPARSE_MMA_HEADER, cuda_src=src, backend="cuda",
    )
    return acc_f32.cast("bfloat16")


_ROW_SPARSE_PACKED = {}
_ROW_SPARSE_PACKED_MAX = 64


def _match_rowscale_grads(grads, full_shape, dtype):
    num_slices = len(grads)
    if num_slices < 2 or num_slices > 16 or len(full_shape) != 3:
        return None
    rows, cols = full_shape[1], full_shape[2]
    base = None
    scales = []
    for g in grads:
        if g is None or g.is_finished or g._producer_op() != "binary.multiply":
            return None
        if _dtype_name(g.dtype) != dtype:
            return None
        inps = g._inputs()
        if len(inps) != 2:
            return None
        a, b = inps[0], inps[1]
        cand_base, cand_scale = None, None
        if (tuple(int(d) for d in a.shape) == (rows, cols)
                and a._storage_is_contiguous() and _dtype_name(a.dtype) == dtype):
            sc = _extract_row_scale_operand(b, rows, dtype)
            if sc is not None:
                cand_base, cand_scale = a, sc
        if cand_base is None and (tuple(int(d) for d in b.shape) == (rows, cols)
                and b._storage_is_contiguous() and _dtype_name(b.dtype) == dtype):
            sc = _extract_row_scale_operand(a, rows, dtype)
            if sc is not None:
                cand_base, cand_scale = b, sc
        if cand_base is None:
            return None
        if base is None:
            base = cand_base
        elif base.var_ptr != cand_base.var_ptr:
            return None
        scales.append(cand_scale)
    return base, scales


def _try_fused_rowscale_stack_axis0(grads, full_shape, dtype, allow_row_sparse=False):
    matched = _match_rowscale_grads(grads, full_shape, dtype)
    if matched is None:
        return None
    base, scales = matched
    num_slices, rows, cols = full_shape
    if (allow_row_sparse and dtype == "bfloat16"
            and rows >= 64 and (cols % 64) == 0 and _sm80_bf16_mma_supported()):
        packed, active_rows, active_count = _compact_rowscale_axis0_cuda(base, scales, full_shape)
        if len(_ROW_SPARSE_PACKED) >= _ROW_SPARSE_PACKED_MAX:
            _ROW_SPARSE_PACKED.pop(next(iter(_ROW_SPARSE_PACKED)))
        _ROW_SPARSE_PACKED[(packed.var_ptr, tuple(packed._saved_storage_version()))] = (active_rows, active_count)
        return packed
    return jt.code(
        full_shape, dtype, [base] + scales,
        cuda_header=_STACK_AXIS0_HEADER,
        cuda_src=_rowscale_stack_axis0_src(num_slices, rows, cols),
        backend="cuda",
    )


def _stack_grads_axis0_cuda(grads, full_shape, dtype, allow_row_sparse=False):
    fused = _try_fused_rowscale_stack_axis0(grads, full_shape, dtype, allow_row_sparse=allow_row_sparse)
    if fused is not None:
        return fused
    num_slices = len(grads)
    if num_slices <= 16:
        present = []
        mask = 0
        for i, g in enumerate(grads):
            if g is not None:
                if _dtype_name(g.dtype) != dtype:
                    g = g.cast(dtype)
                if not g._storage_is_contiguous():
                    g = g.contiguous()
                present.append(g)
                mask |= (1 << i)
        if not present:
            return None
        return jt.code(
            full_shape, dtype, present,
            cuda_header=_STACK_AXIS0_HEADER,
            cuda_src=_stack_axis0_src(num_slices, mask),
            backend="cuda",
        )
    slice_shape = full_shape[1:]
    filled = [
        (g.cast(dtype) if _dtype_name(g.dtype) != dtype else g)
        if g is not None else jt.zeros(slice_shape, dtype=dtype)
        for g in grads
    ]
    return jt.stack(filled, dim=0)
