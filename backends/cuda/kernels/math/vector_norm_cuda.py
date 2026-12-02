"""CUDA Euclidean norms over dense runs of axes followed by columns."""

from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import register_kernel


_ROWS_PER_SEGMENT = 128
_SINGLE_PASS_MAX_ROWS = 256
_MAX_GRID_DIM = 65535


_HEADER = r"""
#include <type/fp16_compute.h>

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <typename T, typename VecT, int VEC>
__device__ __forceinline__ void jt_vn_store_vec(T* out, size_t vec_idx, const float* vals, bool aligned) {
    if (aligned) {
        VecT raw;
        T* op = reinterpret_cast<T*>(&raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) op[k] = static_cast<T>(vals[k]);
        reinterpret_cast<VecT*>(out)[vec_idx] = raw;
    } else {
        T* op = out + vec_idx * VEC;
        #pragma unroll
        for (int k = 0; k < VEC; ++k) op[k] = static_cast<T>(vals[k]);
    }
}

template <int VEC>
__device__ __forceinline__ void jt_vn_store_float(float* out, size_t vec_idx, const float* vals) {
    float* op = out + vec_idx * VEC;
    #pragma unroll
    for (int k = 0; k < VEC; ++k) op[k] = vals[k];
}

template <typename T, typename VecT, int VEC, int BX, int BY, bool FINAL, bool OUT_FP32 = false>
__global__ void vector_norm_columns_vec(
    const T* __restrict__ x,
    float* __restrict__ partial,
    T* __restrict__ out,
    int rows, int vectors, int rows_per_seg
) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int vec = blockIdx.x * BX + lane;
    const int begin = blockIdx.y * rows_per_seg;
    const int end = min(begin + rows_per_seg, rows);
    const size_t base = (size_t)blockIdx.z * rows * vectors + vec;
    const bool aligned = (reinterpret_cast<uintptr_t>(x) & (sizeof(VecT) - 1)) == 0;
    float acc[VEC];
    #pragma unroll
    for (int k = 0; k < VEC; ++k) acc[k] = 0.0f;
    if (vec < vectors) {
        for (int row = begin + warp; row < end; row += BY) {
            const size_t index = base + (size_t)row * vectors;
            if (aligned) {
                VecT raw = reinterpret_cast<const VecT*>(x)[index];
                const T* vp = reinterpret_cast<const T*>(&raw);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    float v = static_cast<float>(vp[k]);
                    acc[k] = fmaf(v, v, acc[k]);
                }
            } else {
                const T* vp = x + index * VEC;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    float v = static_cast<float>(vp[k]);
                    acc[k] = fmaf(v, v, acc[k]);
                }
            }
        }
    }
    __shared__ float sums[BY][VEC][BX];
    #pragma unroll
    for (int k = 0; k < VEC; ++k) sums[warp][k][lane] = acc[k];
    __syncthreads();
    if (warp == 0 && vec < vectors) {
        #pragma unroll
        for (int i = 1; i < BY; ++i) {
            #pragma unroll
            for (int k = 0; k < VEC; ++k) acc[k] += sums[i][k][lane];
        }
        if (FINAL) {
            #pragma unroll
            for (int k = 0; k < VEC; ++k) acc[k] = sqrtf(acc[k]);
            const size_t out_vec_idx = (size_t)blockIdx.z * vectors + vec;
            if (OUT_FP32) {
                jt_vn_store_float<VEC>(partial, out_vec_idx, acc);
            } else {
                const bool out_aligned = (reinterpret_cast<uintptr_t>(out) & (sizeof(VecT) - 1)) == 0;
                jt_vn_store_vec<T, VecT, VEC>(out, out_vec_idx, acc, out_aligned);
            }
        } else {
            float* dst = partial + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * vectors + vec) * VEC;
            #pragma unroll
            for (int k = 0; k < VEC; ++k) dst[k] = acc[k];
        }
    }
}

template <typename T, typename VecT, int VEC, bool OUT_FP32 = false>
__global__ void vector_norm_finish_vec(
    const float* __restrict__ partial,
    T* __restrict__ out,
    float* __restrict__ out_f32,
    int segments, int vectors
) {
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= vectors) return;
    const size_t base = ((size_t)blockIdx.y * segments * vectors + vec) * VEC;
    const size_t step = (size_t)vectors * VEC;
    float acc[VEC];
    #pragma unroll
    for (int k = 0; k < VEC; ++k) acc[k] = 0.0f;
    for (int i = 0; i < segments; ++i) {
        const float* p = partial + base + (size_t)i * step;
        #pragma unroll
        for (int k = 0; k < VEC; ++k) acc[k] += p[k];
    }
    #pragma unroll
    for (int k = 0; k < VEC; ++k) acc[k] = sqrtf(acc[k]);
    const size_t out_vec_idx = (size_t)blockIdx.y * vectors + vec;
    if (OUT_FP32) {
        jt_vn_store_float<VEC>(out_f32, out_vec_idx, acc);
    } else {
        const bool out_aligned = (reinterpret_cast<uintptr_t>(out) & (sizeof(VecT) - 1)) == 0;
        jt_vn_store_vec<T, VecT, VEC>(out, out_vec_idx, acc, out_aligned);
    }
}

template <typename T, typename VecT, int VEC, int BX, int BY, int ROWS_PER_THREAD>
__global__ void grn_apply_nhwc_vec(
    const T* __restrict__ x,
    const float* __restrict__ xg,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int rows, int vectors, int C, float eps
) {
    constexpr int THREADS = BX * BY;
    const int tid = threadIdx.y * BX + threadIdx.x;
    const int b = blockIdx.z;
    const float* xg_b = xg + (size_t)b * C;

    float local_sum = 0.0f;
    if ((C & 3) == 0 && (reinterpret_cast<uintptr_t>(xg_b) & 15u) == 0) {
        const float4* xg4 = reinterpret_cast<const float4*>(xg_b);
        const int c4_end = C >> 2;
        for (int c4 = tid; c4 < c4_end; c4 += THREADS) {
            float4 v = xg4[c4];
            local_sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int c = tid; c < C; c += THREADS) {
            local_sum += __ldg(xg_b + c);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffffu, local_sum, offset);
    }
    __shared__ float warp_sums[THREADS / 32];
    __shared__ float s_inv_denom;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_sums[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < (THREADS / 32)) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) {
            s_inv_denom = 1.0f / (total / static_cast<float>(C) + eps);
        }
    }
    __syncthreads();
    const float inv_denom = s_inv_denom;

    const int vec = blockIdx.x * BX + threadIdx.x;
    const int row_base = (blockIdx.y * BY + threadIdx.y) * ROWS_PER_THREAD;
    if (vec >= vectors || row_base >= rows) return;

    float scale[VEC];
    float bval[VEC];
    const int c0 = vec * VEC;
    const bool w_aligned = (reinterpret_cast<uintptr_t>(weight) & (sizeof(VecT) - 1)) == 0;
    const bool b_aligned = (reinterpret_cast<uintptr_t>(bias) & (sizeof(VecT) - 1)) == 0;
    VecT wraw, braw;
    const T* wp;
    const T* bp;
    if (w_aligned) {
        wraw = reinterpret_cast<const VecT*>(weight)[vec];
        wp = reinterpret_cast<const T*>(&wraw);
    } else {
        wp = weight + c0;
    }
    if (b_aligned) {
        braw = reinterpret_cast<const VecT*>(bias)[vec];
        bp = reinterpret_cast<const T*>(&braw);
    } else {
        bp = bias + c0;
    }
    #pragma unroll
    for (int k = 0; k < VEC; ++k) {
        float xn = __ldg(xg_b + c0 + k) * inv_denom;
        scale[k] = fmaf(static_cast<float>(wp[k]), xn, 1.0f);
        bval[k] = static_cast<float>(bp[k]);
    }

    const bool x_aligned = (reinterpret_cast<uintptr_t>(x) & (sizeof(VecT) - 1)) == 0;
    const bool o_aligned = (reinterpret_cast<uintptr_t>(out) & (sizeof(VecT) - 1)) == 0;
    const size_t batch_row_off = (size_t)b * rows;
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        const int row = row_base + r;
        if (row >= rows) break;
        const size_t idx = (batch_row_off + row) * vectors + vec;
        float yv[VEC];
        if (x_aligned) {
            VecT xraw = reinterpret_cast<const VecT*>(x)[idx];
            const T* xp = reinterpret_cast<const T*>(&xraw);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                yv[k] = fmaf(static_cast<float>(xp[k]), scale[k], bval[k]);
            }
        } else {
            const T* xp = x + idx * VEC;
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                yv[k] = fmaf(static_cast<float>(xp[k]), scale[k], bval[k]);
            }
        }
        jt_vn_store_vec<T, VecT, VEC>(out, idx, yv, o_aligned);
    }
}
"""


def vector_norm_columns_cuda(x, ord, dim, keepdim):
    if (ord != 2 or x.ndim < 2 or jt.flags.amp_reg or x.numel() < (1 << 14)
            or _output_requires_grad(x) or not x._storage_is_contiguous()):
        return None
    dname = dtype_name(x.dtype)
    if dname not in ("float32", "float16", "bfloat16"):
        return None
    if type(dim) is int:
        axes = (dim,)
    elif isinstance(dim, (tuple, list)):
        axes = dim
    else:
        return None
    if not axes or any(type(d) is not int or not -x.ndim <= d < x.ndim for d in axes):
        return None
    axes = sorted(d % x.ndim for d in axes)
    first, end = axes[0], axes[-1] + 1
    if axes != list(range(first, end)) or end == x.ndim:
        return None
    shape = tuple(x.shape)
    batches, rows, columns = prod(shape[:first]), prod(shape[first:end]), prod(shape[end:])
    if (not 0 < batches <= _MAX_GRID_DIM
            or not 16 <= rows <= _ROWS_PER_SEGMENT * _MAX_GRID_DIM
            or not 32 <= columns < (1 << 31) or columns % 4):
        return None
    output_shape = shape[:first] + ((1,) * len(axes) if keepdim else ()) + shape[end:]
    if dname in ("float16", "bfloat16") and columns >= 8192 and columns % 8 == 0:
        vec_t, vec = "uint4", 8
    elif dname in ("float16", "bfloat16"):
        vec_t, vec = "uint2", 4
    else:
        vec_t, vec = "float4", 4
    vectors = columns // vec
    if vectors < 1024:
        bx, by = 8, 16
    elif vectors < 2048:
        bx, by = 16, 8
    else:
        bx, by = 32, 8
    if rows <= _SINGLE_PASS_MAX_ROWS:
        rows_per_seg = rows
        segments = 1
    else:
        x_blocks = (vectors + bx - 1) // bx
        rows_per_seg = 64 if batches * x_blocks * ((rows + 127) // 128) < 128 else _ROWS_PER_SEGMENT
        segments = (rows + rows_per_seg - 1) // rows_per_seg
        if segments > _MAX_GRID_DIM:
            rows_per_seg = _ROWS_PER_SEGMENT
            segments = (rows + rows_per_seg - 1) // rows_per_seg
    tile_launch = f"dim3(({vectors} + {bx - 1}) / {bx}, {segments}, {batches}), dim3({bx}, {by})"
    if segments == 1:
        return jt.code(output_shape, x.dtype, [x], cuda_header=_HEADER, cuda_src=f"""
            vector_norm_columns_vec<in0_type, {vec_t}, {vec}, {bx}, {by}, true><<<{tile_launch}>>>(
                in0_p, nullptr, out0_p, {rows}, {vectors}, {rows_per_seg});
            CHECK(cudaGetLastError() == cudaSuccess);
        """).stop_grad()
    result, _ = jt.code([output_shape, (batches, segments, columns)], [x.dtype, "float32"],
                        [x], cuda_header=_HEADER, cuda_src=f"""
        vector_norm_columns_vec<in0_type, {vec_t}, {vec}, {bx}, {by}, false><<<{tile_launch}>>>(
            in0_p, out1_p, nullptr, {rows}, {vectors}, {rows_per_seg});
        vector_norm_finish_vec<in0_type, {vec_t}, {vec}, false><<<dim3(({vectors} + 255) / 256, {batches}), 256>>>(
            out1_p, out0_p, nullptr, {segments}, {vectors});
        CHECK(cudaGetLastError() == cudaSuccess);
    """)
    return result.stop_grad()


def grn_nhwc_cuda(x, weight, bias, eps=1e-6):
    """Fused CUDA Global Response Normalization on contiguous 4-D NHWC tensors."""
    from jittor._core.var import device_scope_like

    if (not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.amp_reg
            or x.ndim != 4 or not x._storage_is_contiguous()
            or not weight._storage_is_contiguous() or not bias._storage_is_contiguous()
            or _output_requires_grad(x, weight, bias)):
        return None
    dname = dtype_name(x.dtype)
    if dname not in ("float32", "float16", "bfloat16"):
        return None
    if dtype_name(weight.dtype) != dname or dtype_name(bias.dtype) != dname:
        return None
    batches, h, w, columns = (int(s) for s in x.shape)
    rows = h * w
    if (not 0 < batches <= _MAX_GRID_DIM
            or not 1 <= rows <= _ROWS_PER_SEGMENT * _MAX_GRID_DIM
            or not 32 <= columns <= 16384 or columns % 4
            or int(weight.numel()) != columns or int(bias.numel()) != columns):
        return None

    # Norm vectorization (4-wide for small C to saturate SMs, 8-wide for large C)
    if dname in ("float16", "bfloat16") and columns >= 8192 and columns % 8 == 0:
        n_vec_t, n_vec = "uint4", 8
    elif dname in ("float16", "bfloat16"):
        n_vec_t, n_vec = "uint2", 4
    else:
        n_vec_t, n_vec = "float4", 4
    n_vectors = columns // n_vec
    if n_vectors < 1024:
        n_bx, n_by = 8, 16
    elif n_vectors < 2048:
        n_bx, n_by = 16, 8
    else:
        n_bx, n_by = 32, 8
    if rows <= _SINGLE_PASS_MAX_ROWS:
        rows_per_seg = rows
        segments = 1
    else:
        x_blocks = (n_vectors + n_bx - 1) // n_bx
        rows_per_seg = 64 if batches * x_blocks * ((rows + 127) // 128) < 128 else _ROWS_PER_SEGMENT
        segments = (rows + rows_per_seg - 1) // rows_per_seg
        if segments > _MAX_GRID_DIM:
            rows_per_seg = _ROWS_PER_SEGMENT
            segments = (rows + rows_per_seg - 1) // rows_per_seg

    # Apply vectorization (128-bit uint4 for FP16/BF16 when C % 8 == 0)
    if dname in ("float16", "bfloat16") and columns % 8 == 0:
        a_vec_t, a_vec = "uint4", 8
    elif dname in ("float16", "bfloat16"):
        a_vec_t, a_vec = "uint2", 4
    else:
        a_vec_t, a_vec = "float4", 4
    a_vectors = columns // a_vec
    if a_vectors % 32 == 0 or a_vectors >= 64:
        a_bx, a_by = 32, 4
    else:
        a_bx, a_by = 16, 8
    ax_blocks = (a_vectors + a_bx - 1) // a_bx
    rows_per_t = 1
    while rows_per_t < 8:
        cand = rows_per_t * 2
        y_blocks = (rows + a_by * cand - 1) // (a_by * cand)
        if batches * ax_blocks * y_blocks >= 128:
            rows_per_t = cand
        else:
            break
    ay_blocks = (rows + a_by * rows_per_t - 1) // (a_by * rows_per_t)

    norm_launch = f"dim3(({n_vectors} + {n_bx - 1}) / {n_bx}, {segments}, {batches}), dim3({n_bx}, {n_by})"
    apply_launch = f"dim3({ax_blocks}, {ay_blocks}, {batches}), dim3({a_bx}, {a_by})"
    eps_f = float(eps)

    with device_scope_like(x):
        if segments == 1:
            result, _ = jt.code(
                [x.shape, (batches, columns)],
                [x.dtype, "float32"],
                [x, weight, bias],
                data={"eps": eps_f},
                cuda_header=_HEADER,
                cuda_src=f"""
                    vector_norm_columns_vec<in0_type, {n_vec_t}, {n_vec}, {n_bx}, {n_by}, true, true><<<{norm_launch}>>>(
                        in0_p, out1_p, nullptr, {rows}, {n_vectors}, {rows_per_seg});
                    grn_apply_nhwc_vec<in0_type, {a_vec_t}, {a_vec}, {a_bx}, {a_by}, {rows_per_t}><<<{apply_launch}>>>(
                        in0_p, out1_p, in1_p, in2_p, out0_p, {rows}, {a_vectors}, {columns}, static_cast<float>(data["eps"]));
                    CHECK(cudaGetLastError() == cudaSuccess);
                """,
            )
            return result.stop_grad()
        result, _, _ = jt.code(
            [x.shape, (batches, columns), (batches, segments, columns)],
            [x.dtype, "float32", "float32"],
            [x, weight, bias],
            data={"eps": eps_f},
            cuda_header=_HEADER,
            cuda_src=f"""
                vector_norm_columns_vec<in0_type, {n_vec_t}, {n_vec}, {n_bx}, {n_by}, false, false><<<{norm_launch}>>>(
                    in0_p, out2_p, nullptr, {rows}, {n_vectors}, {rows_per_seg});
                vector_norm_finish_vec<in0_type, {n_vec_t}, {n_vec}, true><<<dim3(({n_vectors} + 255) / 256, {batches}), 256>>>(
                    out2_p, nullptr, out1_p, {segments}, {n_vectors});
                grn_apply_nhwc_vec<in0_type, {a_vec_t}, {a_vec}, {a_bx}, {a_by}, {rows_per_t}><<<{apply_launch}>>>(
                    in0_p, out1_p, in1_p, in2_p, out0_p, {rows}, {a_vectors}, {columns}, static_cast<float>(data["eps"]));
                CHECK(cudaGetLastError() == cudaSuccess);
            """,
        )
        return result.stop_grad()


register_kernel("linalg.vector_norm", "cuda", vector_norm_columns_cuda,
                dtypes={"float32", "float16", "bfloat16"})
