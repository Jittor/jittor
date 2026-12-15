"""Single-token gated delta rule with fixed FP32 reductions on HIP."""

from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_FLOAT_DTYPES = ("float16", "bfloat16", "float32")


def supported(query, key, value, g, beta, initial_state, *,
              output_final_state=True, use_qk_l2norm_in_kernel=False):
    args = (query, key, value, g, beta)
    if initial_state is not None:
        args += (initial_state,)
    if (not all(isinstance(arg, jt.Var) for arg in args)
            or not all(dtype_name(arg.dtype) in _FLOAT_DTYPES for arg in args)
            or jt.flags.amp_reg or _output_requires_grad(*args)
            or type(output_final_state) is not bool
            or type(use_qk_l2norm_in_kernel) is not bool):
        return False
    if query.ndim != 4 or tuple(key.shape) != tuple(query.shape) or value.ndim != 4:
        return False
    batch, length, heads, key_width = query.shape
    value_width = value.shape[-1]
    if (length != 1 or batch <= 0 or heads <= 0
            or not 0 < key_width <= 256 or not 0 < value_width <= 256
            or batch * heads * ((value_width + 15) // 16) > 2147483647
            or tuple(value.shape) != (batch, 1, heads, value_width)
            or tuple(g.shape) != (batch, 1, heads)
            or tuple(beta.shape) != (batch, 1, heads)):
        return False
    return (initial_state is None or (
        dtype_name(initial_state.dtype) == "float32"
        and tuple(initial_state.shape) == (batch, heads, key_width, value_width)))


@lru_cache(maxsize=128)
def _source(key_width, value_width, normalize, has_state, keep_state):
    return r'''
    __global__ __launch_bounds__(128) static void hip_gated_delta_decode(
            const in0_type* query, const in1_type* key, const in2_type* value,
            const in3_type* g, const in4_type* beta, const float* state,
            out0_type* output, float* next_state, long long total_blocks) {
        #pragma clang fp contract(off)
        constexpr int key_width = %(key_width)d;
        constexpr int value_width = %(value_width)d;
        constexpr int column_lanes = 16;
        constexpr int row_lanes = 8;
        constexpr int threads = column_lanes * row_lanes;
        constexpr int tiles = (value_width + column_lanes - 1) / column_lanes;
        constexpr int rows_per_lane = (key_width + row_lanes - 1) / row_lanes;
        const int column_lane = threadIdx.x %% column_lanes;
        const int row_lane = threadIdx.x / column_lanes;

        __shared__ float query_row[key_width], key_row[key_width];
        __shared__ float query_squares[threads], key_squares[threads];
        __shared__ float partial[row_lanes][column_lanes];
        __shared__ float decay, update_scale;
        for (long long blk = blockIdx.x; blk < total_blocks; blk += gridDim.x) {
            const long long head = blk / tiles;
            const int column = int(blk %% tiles) * column_lanes + column_lane;
            if (threadIdx.x == 0) {
                decay = expf(float(g[head]));
                update_scale = float(beta[head]);
            }
            float query_sum = 0.0f;
            float key_sum = 0.0f;
            for (int row = threadIdx.x; row < key_width; row += threads) {
                const float qi = float(query[head * key_width + row]);
                const float ki = float(key[head * key_width + row]);
                query_row[row] = qi;
                key_row[row] = ki;
                if (%(normalize)d) {
                    query_sum += qi * qi;
                    key_sum += ki * ki;
                }
            }
            float q_scale = 0.0f, k_scale = 0.0f;
            float q_eps = 1e-6f, k_eps = 1e-6f;
            if (%(normalize)d) {
                query_squares[threadIdx.x] = query_sum;
                key_squares[threadIdx.x] = key_sum;
                __syncthreads();
                for (int stride = threads / 2; stride; stride /= 2) {
                    if (threadIdx.x < stride) {
                        query_squares[threadIdx.x] += query_squares[threadIdx.x + stride];
                        key_squares[threadIdx.x] += key_squares[threadIdx.x + stride];
                    }
                    __syncthreads();
                }
                const float q_total = query_squares[0];
                const float k_total = key_squares[0];
                if (!isfinite(q_total)) {
                    __syncthreads();
                    float q_max = 0.0f;
                    for (int row = threadIdx.x; row < key_width; row += threads)
                        q_max = fmaxf(q_max, fabsf(query_row[row]));
                    query_squares[threadIdx.x] = q_max;
                    __syncthreads();
                    for (int stride = threads / 2; stride; stride /= 2) {
                        if (threadIdx.x < stride)
                            query_squares[threadIdx.x] = fmaxf(query_squares[threadIdx.x], query_squares[threadIdx.x + stride]);
                        __syncthreads();
                    }
                    q_max = query_squares[0];
                    if (isfinite(q_max) && q_max > 0.0f) {
                        __syncthreads();
                        q_scale = q_max;
                        q_eps = (1e-6f / q_max) / q_max;
                        float qs = 0.0f;
                        for (int row = threadIdx.x; row < key_width; row += threads) {
                            const float v = query_row[row] / q_max;
                            qs += v * v;
                        }
                        query_squares[threadIdx.x] = qs;
                        __syncthreads();
                        for (int stride = threads / 2; stride; stride /= 2) {
                            if (threadIdx.x < stride)
                                query_squares[threadIdx.x] += query_squares[threadIdx.x + stride];
                            __syncthreads();
                        }
                    } else {
                        __syncthreads();
                        if (threadIdx.x == 0) query_squares[0] = q_total;
                        __syncthreads();
                    }
                }
                if (!isfinite(k_total)) {
                    __syncthreads();
                    float k_max = 0.0f;
                    for (int row = threadIdx.x; row < key_width; row += threads)
                        k_max = fmaxf(k_max, fabsf(key_row[row]));
                    key_squares[threadIdx.x] = k_max;
                    __syncthreads();
                    for (int stride = threads / 2; stride; stride /= 2) {
                        if (threadIdx.x < stride)
                            key_squares[threadIdx.x] = fmaxf(key_squares[threadIdx.x], key_squares[threadIdx.x + stride]);
                        __syncthreads();
                    }
                    k_max = key_squares[0];
                    if (isfinite(k_max) && k_max > 0.0f) {
                        __syncthreads();
                        k_scale = k_max;
                        k_eps = (1e-6f / k_max) / k_max;
                        float ks = 0.0f;
                        for (int row = threadIdx.x; row < key_width; row += threads) {
                            const float v = key_row[row] / k_max;
                            ks += v * v;
                        }
                        key_squares[threadIdx.x] = ks;
                        __syncthreads();
                        for (int stride = threads / 2; stride; stride /= 2) {
                            if (threadIdx.x < stride)
                                key_squares[threadIdx.x] += key_squares[threadIdx.x + stride];
                            __syncthreads();
                        }
                    } else {
                        __syncthreads();
                        if (threadIdx.x == 0) key_squares[0] = k_total;
                        __syncthreads();
                    }
                }
            }
            const float query_norm = %(normalize)d ? rsqrtf(query_squares[0] + q_eps) : 1.0f;
            const float key_norm = %(normalize)d ? rsqrtf(key_squares[0] + k_eps) : 1.0f;
            // PyTorch first normalizes the query and then divides by sqrt(K).
            const float query_scale = %(query_scale).9ef;
            for (int row = threadIdx.x; row < key_width; row += threads) {
                const float qv = q_scale > 0.0f ? (query_row[row] / q_scale) : query_row[row];
                const float kv = k_scale > 0.0f ? (key_row[row] / k_scale) : key_row[row];
                query_row[row] = (qv * query_norm) * query_scale;
                key_row[row] = kv * key_norm;
            }
            __syncthreads();

            // Keep the decayed state in registers across the key contraction.
            // Consecutive lanes visit consecutive value columns of each state row.
            float decayed[rows_per_lane];
            float memory_sum = 0.0f;
            if (column < value_width) {
                #pragma unroll
                for (int index = 0; index < rows_per_lane; ++index) {
                    const int row = row_lane + index * row_lanes;
                    if (row < key_width) {
                        const long long address = (head * key_width + row) * value_width + column;
                        const float previous = %(has_state)d ? state[address] : 0.0f;
                        decayed[index] = previous * decay;
                        memory_sum += decayed[index] * key_row[row];
                    }
                }
            }
            partial[row_lane][column_lane] = memory_sum;
            __syncthreads();
            for (int stride = row_lanes / 2; stride; stride /= 2) {
                if (row_lane < stride)
                    partial[row_lane][column_lane] += partial[row_lane + stride][column_lane];
                __syncthreads();
            }
            const float delta = column < value_width
                ? (float(value[head * value_width + column]) - partial[0][column_lane]) * update_scale
                : 0.0f;
            __syncthreads(); // All lanes have read the first reduction before reusing scratch.

            float output_sum = 0.0f;
            if (column < value_width) {
                #pragma unroll
                for (int index = 0; index < rows_per_lane; ++index) {
                    const int row = row_lane + index * row_lanes;
                    if (row < key_width) {
                        const float updated = decayed[index] + key_row[row] * delta;
                        if (%(keep_state)d)
                            next_state[(head * key_width + row) * value_width + column] = updated;
                        output_sum += updated * query_row[row];
                    }
                }
            }
            partial[row_lane][column_lane] = output_sum;
            __syncthreads();
            for (int stride = row_lanes / 2; stride; stride /= 2) {
                if (row_lane < stride)
                    partial[row_lane][column_lane] += partial[row_lane + stride][column_lane];
                __syncthreads();
            }
            if (row_lane == 0 && column < value_width)
                output[head * value_width + column] = out0_type(partial[0][column_lane]);
            __syncthreads();
        }
    }
    const long long total_blocks = (long long)in0->shape[0] * in0->shape[2] * ((%(value_width)d + 15) / 16);
    const int grid_blocks = int(std::min<long long>(total_blocks, 65535));
    if (total_blocks > 0) {
        hip_gated_delta_decode<<<grid_blocks, 128>>>(in0_p, in1_p, in2_p, in3_p, in4_p,
                                                     %(state)s, out0_p, %(next_state)s, total_blocks);
        CHECK(hipGetLastError() == hipSuccess);
    }
    ''' % dict(key_width=key_width, value_width=value_width, normalize=int(normalize),
               has_state=int(has_state), keep_state=int(keep_state),
               query_scale=key_width ** -0.5, state="in5_p" if has_state else "nullptr",
               next_state="out1_p" if keep_state else "nullptr")


_HEADER = "#include <algorithm>\n#include <cmath>\n#include <hip/hip_runtime.h>"


def gated_delta_decode(query, key, value, g, beta, initial_state, *,
                       output_final_state=True, use_qk_l2norm_in_kernel=False):
    args = (query, key, value, g, beta)
    if initial_state is not None:
        args += (initial_state,)
    inputs = [arg if arg._storage_is_contiguous() else arg.contiguous() for arg in args]
    batch, _, heads, key_width = query.shape
    value_width = value.shape[-1]
    source = _source(key_width, value_width, use_qk_l2norm_in_kernel,
                     initial_state is not None, output_final_state)
    output_shape = (batch, 1, heads, value_width)
    if output_final_state:
        state_shape = (batch, heads, key_width, value_width)
        output, state = jt.code([output_shape, state_shape], [query.dtype, jt.float32], inputs,
                                cuda_header=_HEADER, cuda_src=source,
                                backend="rocm")
        return _stop_grad_outputs(output), _stop_grad_outputs(state)
    output = jt.code(output_shape, query.dtype, inputs,
                     cuda_header=_HEADER, cuda_src=source,
                     backend="rocm")
    return _stop_grad_outputs(output), None
