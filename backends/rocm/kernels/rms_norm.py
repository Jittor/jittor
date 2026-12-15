"""Native HIP inference RMS normalization with FP32 accumulation."""

from functools import lru_cache
import math

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

from .rms_norm_training import _affine_contract, _forward, _residual_contract, _row_contract


def _supported(x, weight, epsilon, *, single_round):
    if not isinstance(x, jt.Var) or not isinstance(weight, jt.Var):
        return False
    dtype = dtype_name(x.dtype)
    weight_dtype = dtype_name(weight.dtype)
    if dtype not in ('float32', 'float16', 'bfloat16') or (
            weight_dtype != dtype and not (single_round and weight_dtype == 'float32')):
        return False
    if _output_requires_grad(x, weight) or jt.flags.amp_reg:
        return False
    if not x.ndim or not 0 < x.shape[-1] <= 8192:
        return False
    if x.numel() // x.shape[-1] > 2147483647:
        return False
    if tuple(weight.shape) != (x.shape[-1],):
        return False
    return type(epsilon) in (int, float) and math.isfinite(epsilon) and epsilon > 0


def supported(x, weight, epsilon=1e-6):
    return _supported(x, weight, epsilon, single_round=False)


def supports_single_round(x, weight, epsilon=1e-6, weight_offset=0.0):
    return (type(weight_offset) in (int, float) and weight_offset in (0.0, 1.0)
            and _supported(x, weight, epsilon, single_round=True)
            and x._storage_is_contiguous() and weight._storage_is_contiguous())


def supports_gated(x, weight, gate, epsilon=1e-6):
    return (_supported(x, weight, epsilon, single_round=False)
            and isinstance(gate, jt.Var) and gate.shape == x.shape
            and dtype_name(gate.dtype) in (dtype_name(x.dtype), 'float32')
            and not _output_requires_grad(gate)
            and all(t._storage_is_contiguous() for t in (x, weight, gate)))


@lru_cache(maxsize=128)
def _source(width, threads, epsilon, single_round, weight_offset, gated=False):
    normalized = '(scale > 0.0f ? (float(x[index]) / scale) : float(x[index])) * inverse'
    if not single_round:
        normalized = 'float(in0_type(' + normalized + '))'
    affine = 'float(weight[i])' if weight_offset == 0.0 else '(1.0f + float(weight[i]))'
    finish = 'y[index] = out0_type(normalized * ' + affine + ');'
    if gated:
        # Round the affine product before applying the FP32 SiLU gate.
        finish = """const float scaled = float(in0_type(float(weight[i]) * normalized));
            const float g = float(gate[index]);
            const float silu = g * (1.0f / (1.0f + expf(-g)));
            y[index] = out0_type(scaled * silu);"""
    # Keep the sub-wave tree for tiny rows. Larger rows use wave reductions
    # and only one block barrier; the aligned path keeps input packs live
    # across that barrier instead of loading the row twice.
    scalar = r'''
    __global__ __launch_bounds__(%(threads)d) static void hip_rms_norm(
            const in0_type* x, const in1_type* weight%(gate_arg)s, out0_type* y) {
        const long long row = blockIdx.x;
        const int tid = threadIdx.x;
        __shared__ float sums[%(threads)d];
        float sum = 0.0f;
        for (int i = tid; i < %(width)d; i += %(threads)d) {
            float v = float(x[row * %(width)d + i]);
            sum += v * v;
        }
        if (%(threads)d >= warpSize) {
            for (int offset = warpSize / 2; offset; offset >>= 1)
                sum += __shfl_down(sum, offset, warpSize);
            if (tid %% warpSize == 0) sums[tid / warpSize] = sum;
            __syncthreads();
            sum = 0.f;
            for (int i = 0; i < %(threads)d / warpSize; ++i) sum += sums[i];
        } else {
            sums[tid] = sum;
            __syncthreads();
            for (int stride = %(threads)d / 2; stride; stride >>= 1) {
                if (tid < stride) sums[tid] += sums[tid + stride];
                __syncthreads();
            }
            sum = sums[0];
        }
        float scale = 0.0f;
        if (!isfinite(sum)) {
            __syncthreads();
            float max_abs = 0.0f;
            for (int i = tid; i < %(width)d; i += %(threads)d)
                max_abs = fmaxf(max_abs, fabsf(float(x[row * %(width)d + i])));
            if (%(threads)d >= warpSize) {
                for (int offset = warpSize / 2; offset; offset >>= 1)
                    max_abs = fmaxf(max_abs, __shfl_down(max_abs, offset, warpSize));
                if (tid %% warpSize == 0) sums[tid / warpSize] = max_abs;
                __syncthreads();
                max_abs = 0.0f;
                for (int i = 0; i < %(threads)d / warpSize; ++i) max_abs = fmaxf(max_abs, sums[i]);
            } else {
                sums[tid] = max_abs;
                __syncthreads();
                for (int stride = %(threads)d / 2; stride; stride >>= 1) {
                    if (tid < stride) sums[tid] = fmaxf(sums[tid], sums[tid + stride]);
                    __syncthreads();
                }
                max_abs = sums[0];
            }
            if (isfinite(max_abs) && max_abs > 0.0f) {
                __syncthreads();
                scale = max_abs;
                float scaled_sum = 0.0f;
                for (int i = tid; i < %(width)d; i += %(threads)d) {
                    float v = float(x[row * %(width)d + i]) / scale;
                    scaled_sum += v * v;
                }
                if (%(threads)d >= warpSize) {
                    for (int offset = warpSize / 2; offset; offset >>= 1)
                        scaled_sum += __shfl_down(scaled_sum, offset, warpSize);
                    if (tid %% warpSize == 0) sums[tid / warpSize] = scaled_sum;
                    __syncthreads();
                    scaled_sum = 0.0f;
                    for (int i = 0; i < %(threads)d / warpSize; ++i) scaled_sum += sums[i];
                } else {
                    sums[tid] = scaled_sum;
                    __syncthreads();
                    for (int stride = %(threads)d / 2; stride; stride >>= 1) {
                        if (tid < stride) sums[tid] += sums[tid + stride];
                        __syncthreads();
                    }
                    scaled_sum = sums[0];
                }
                sum = scaled_sum;
            }
        }
        const float eff_eps = scale > 0.0f ? (%(epsilon).9ef / scale) / scale : %(epsilon).9ef;
        float inverse = rsqrtf(sum / %(width)d.0f + eff_eps);
        for (int i = tid; i < %(width)d; i += %(threads)d) {
            const long long index = row * %(width)d + i;
            const float normalized = %(normalized)s;
            %(finish)s
        }
        return;
    }
    ''' % dict(width=width, threads=threads, epsilon=float(epsilon),
               normalized=normalized, finish=finish,
               gate_arg=', const in2_type* gate' if gated else '')
    wave = not gated and 32 <= width <= 128 and width % 32 == 0
    if wave:
        scalar += _wave_source(width, epsilon, single_round, weight_offset)
    packed = not gated and width >= 256 and width % 4 == 0
    packed_threads = min(threads, 64 if width <= 512 else 128 if width <= 1024 else 256)
    if packed:
        scalar += _packed_source(width, packed_threads, epsilon, single_round, weight_offset)
    launch = r'''
    const long long rows = in0->num / %(width)d;
    if (rows) {
        %(kernel_launch)s
        CHECK(hipGetLastError() == hipSuccess);
    }
    '''
    kernel_launch = 'hip_rms_norm<<<rows, %d>>>(in0_p, in1_p%s, out0_p);' % (
        threads, ', in2_p' if gated else '')
    if wave:
        kernel_launch = r'''
        if (rows >= 1024)
            hip_wave_rms_norm<<<(rows + 3) / 4, 128>>>(in0_p, in1_p, out0_p, rows);
        else
        ''' + kernel_launch
    if packed:
        kernel_launch = r'''
        if (%(width)d %% (16 / sizeof(in0_type)) == 0 &&
            ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p) |
              reinterpret_cast<uintptr_t>(out0_p)) & 15) == 0)
            hip_packed_rms_norm<<<rows, %(threads)d>>>(in0_p, in1_p, out0_p);
        else
        ''' % dict(width=width, threads=packed_threads) + kernel_launch
    return scalar + launch % dict(width=width, kernel_launch=kernel_launch)


def _wave_source(width, epsilon, single_round, weight_offset):
    # Keep short rows in registers and share a workgroup across four rows
    # when throughput dominates. Small batches retain the original launch.
    return r'''
    __global__ __launch_bounds__(128) static void hip_wave_rms_norm(
            const in0_type* x, const in1_type* weight, out0_type* y, long long rows) {
        constexpr int group = 32, threads = 128;
        constexpr int width = %(width)d, items = (width + group - 1) / group;
        const int lane = threadIdx.x %% group;
        const long long row = (long long)blockIdx.x * (threads / group) + threadIdx.x / group;
        if (row >= rows) return;
        const long long base = row * width;
        float values[items], sum = 0.f;
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = lane + j * group;
            const float v = i < width ? float(x[base + i]) : 0.f;
            values[j] = v;
            sum += v * v;
        }
        for (int offset = group / 2; offset; offset >>= 1)
            sum += __shfl_xor(sum, offset, group);
        float eps = %(epsilon).9ef;
        if (!isfinite(sum)) {
            float max_abs = 0.f;
            #pragma unroll
            for (int j = 0; j < items; ++j) max_abs = fmaxf(max_abs, fabsf(values[j]));
            for (int offset = group / 2; offset; offset >>= 1)
                max_abs = fmaxf(max_abs, __shfl_xor(max_abs, offset, group));
            if (isfinite(max_abs) && max_abs > 0.f) {
                sum = 0.f;
                #pragma unroll
                for (int j = 0; j < items; ++j) {
                    values[j] /= max_abs;
                    sum += values[j] * values[j];
                }
                for (int offset = group / 2; offset; offset >>= 1)
                    sum += __shfl_xor(sum, offset, group);
                eps = (eps / max_abs) / max_abs;
            }
        }
        const float inverse = rsqrtf(sum / width + eps);
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = lane + j * group;
            if (i < width) {
                float normalized = values[j] * inverse;
                %(round_norm)s
                y[base + i] = out0_type(normalized * (%(offset)sfloat(weight[i])));
            }
        }
        return;
    }
    ''' % dict(width=width, epsilon=float(epsilon),
               round_norm='' if single_round else 'normalized = float(in0_type(normalized));',
               offset='1.f + ' if weight_offset else '')


def _packed_source(width, threads, epsilon, single_round, weight_offset):
    return r'''
    __global__ __launch_bounds__(%(threads)d) static void hip_packed_rms_norm(
            const in0_type* x, const in1_type* weight, out0_type* y) {
        constexpr int width = %(width)d, threads = %(threads)d;
        constexpr int pack = 16 / sizeof(in0_type);
        constexpr int items = (width + threads * pack - 1) / (threads * pack);
        const long long base = (long long)blockIdx.x * width;
        const int tid = threadIdx.x;
        __shared__ float sums[threads / 32];
        float values[items][pack];
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = (tid + j * threads) * pack;
            alignas(16) in0_type input[pack];
            if (i + pack <= width)
                __builtin_memcpy(input, __builtin_assume_aligned(x + base + i, 16), sizeof(input));
            #pragma unroll
            for (int k = 0; k < pack; ++k) {
                float v = i + pack <= width ? float(input[k]) : 0.f;
                values[j][k] = v;
                sum += v * v;
            }
        }
        if (threads == warpSize) {
            for (int offset = warpSize / 2; offset; offset >>= 1)
                sum += __shfl_xor(sum, offset, warpSize);
        } else {
            for (int offset = warpSize / 2; offset; offset >>= 1)
                sum += __shfl_down(sum, offset, warpSize);
            if (tid %% warpSize == 0) sums[tid / warpSize] = sum;
            __syncthreads();
            sum = 0.f;
            for (int g = 0; g < threads / warpSize; ++g) sum += sums[g];
        }
        float eps = %(epsilon).9ef;
        if (!isfinite(sum)) {
            float max_abs = 0.f;
            #pragma unroll
            for (int j = 0; j < items; ++j)
                #pragma unroll
                for (int k = 0; k < pack; ++k)
                    max_abs = fmaxf(max_abs, fabsf(values[j][k]));
            if (threads == warpSize) {
                for (int offset = warpSize / 2; offset; offset >>= 1)
                    max_abs = fmaxf(max_abs, __shfl_xor(max_abs, offset, warpSize));
            } else {
                __syncthreads();
                for (int offset = warpSize / 2; offset; offset >>= 1)
                    max_abs = fmaxf(max_abs, __shfl_down(max_abs, offset, warpSize));
                if (tid %% warpSize == 0) sums[tid / warpSize] = max_abs;
                __syncthreads();
                max_abs = 0.f;
                for (int g = 0; g < threads / warpSize; ++g) max_abs = fmaxf(max_abs, sums[g]);
            }
            if (isfinite(max_abs) && max_abs > 0.f) {
                sum = 0.f;
                #pragma unroll
                for (int j = 0; j < items; ++j)
                    #pragma unroll
                    for (int k = 0; k < pack; ++k) {
                        values[j][k] /= max_abs;
                        sum += values[j][k] * values[j][k];
                    }
                if (threads == warpSize) {
                    for (int offset = warpSize / 2; offset; offset >>= 1)
                        sum += __shfl_xor(sum, offset, warpSize);
                } else {
                    __syncthreads();
                    for (int offset = warpSize / 2; offset; offset >>= 1)
                        sum += __shfl_down(sum, offset, warpSize);
                    if (tid %% warpSize == 0) sums[tid / warpSize] = sum;
                    __syncthreads();
                    sum = 0.f;
                    for (int g = 0; g < threads / warpSize; ++g) sum += sums[g];
                }
                eps = (eps / max_abs) / max_abs;
            }
        }
        const float inverse = rsqrtf(sum / width + eps);
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = (tid + j * threads) * pack;
            if (i + pack <= width) {
                alignas(16) in1_type scale[pack];
                alignas(16) out0_type output[pack];
                __builtin_memcpy(scale, __builtin_assume_aligned(weight + i, 16), sizeof(scale));
                #pragma unroll
                for (int k = 0; k < pack; ++k) {
                    float normalized = values[j][k] * inverse;
                    %(round_norm)s
                    output[k] = out0_type(normalized * (%(offset)sfloat(scale[k])));
                }
                __builtin_memcpy(__builtin_assume_aligned(y + base + i, 16), output, sizeof(output));
            }
        }
        return;
    }
    ''' % dict(width=width, threads=threads, epsilon=float(epsilon),
               round_norm='' if single_round else 'normalized = float(in0_type(normalized));',
               offset='1.f + ' if weight_offset else '')


def rms_norm(x, weight, epsilon=1e-6):
    if not supported(x, weight, epsilon):
        return None
    return _rms_norm(x, weight, epsilon, single_round=False, weight_offset=0.0)


def _residual_operands(x):
    # A plain, still-lazy binary.add owns the two exact input Vars. Do not
    # replace an add with broadcasting, promotion, in-place dependency edges,
    # or an already materialized value. Reading both inputs in one graph call
    # also avoids an intervening auto-flush between separate operand reads.
    if x.is_finished or x._producer_op() != 'binary.add':
        return None
    operands = x._inputs()
    if len(operands) != 2:
        return None
    a, b = operands
    if (a.shape != x.shape or b.shape != x.shape
            or a.dtype != x.dtype or b.dtype != x.dtype
            or not a._storage_is_contiguous() or not b._storage_is_contiguous()
            or _output_requires_grad(a,b)):
        return None
    return a,b


@lru_cache(maxsize=128)
def _residual_source(width, threads, epsilon, packed=False):
    # The public residual add rounds to the input storage dtype *before* the
    # norm statistic. Retain those rounded values in registers through the
    # reduction, so there is no score-sized residual buffer or second read.
    items = (width + threads - 1)//threads
    scalar = r'''
    __global__ __launch_bounds__(%(threads)d) static void hip_residual_rms_norm(const in0_type* a, const in1_type* weight,
            const in2_type* b, out0_type* y) {
        const long long row = blockIdx.x;
        const int tid = threadIdx.x, lane = tid %% 32, group = tid / 32;
        __shared__ float sums[%(groups)d];
        float values[%(items)d];
        float sum = 0.f;
        #pragma unroll
        for (int j=0; j<%(items)d; ++j) {
            const int i=tid+j*%(threads)d;
            float v=0.f;
            if (i<%(width)d) {
                const long long index=row*%(width)d+i;
                v=float(in0_type(float(a[index])+float(b[index])));
            }
            values[j]=v;
            sum += v*v;
        }
        for (int offset=16;offset;offset>>=1) sum += __shfl_down(sum,offset,32);
        if (lane==0) sums[group]=sum;
        __syncthreads();
        if (group==0) {
            float total=lane<%(groups)d ? sums[lane] : 0.f;
            for (int offset=16;offset;offset>>=1) total += __shfl_down(total,offset,32);
            if (lane==0) sums[0]=total;
        }
        __syncthreads();
        float total=sums[0], eps=%(epsilon).9ef;
        if (!isfinite(total)) {
            __syncthreads();
            float max_abs=0.f;
            #pragma unroll
            for (int j=0;j<%(items)d;++j) max_abs=fmaxf(max_abs,fabsf(values[j]));
            for (int offset=16;offset;offset>>=1) max_abs=fmaxf(max_abs,__shfl_down(max_abs,offset,32));
            if (lane==0) sums[group]=max_abs;
            __syncthreads();
            if (group==0) {
                float m=lane<%(groups)d ? sums[lane] : 0.f;
                for (int offset=16;offset;offset>>=1) m=fmaxf(m,__shfl_down(m,offset,32));
                if (lane==0) sums[0]=m;
            }
            __syncthreads();
            const float max_v=sums[0];
            if (isfinite(max_v) && max_v>0.f) {
                __syncthreads();
                sum=0.f;
                #pragma unroll
                for (int j=0;j<%(items)d;++j) { values[j]/=max_v; sum+=values[j]*values[j]; }
                for (int offset=16;offset;offset>>=1) sum+=__shfl_down(sum,offset,32);
                if (lane==0) sums[group]=sum;
                __syncthreads();
                if (group==0) {
                    float s=lane<%(groups)d ? sums[lane] : 0.f;
                    for (int offset=16;offset;offset>>=1) s+=__shfl_down(s,offset,32);
                    if (lane==0) sums[0]=s;
                }
                __syncthreads();
                total=sums[0];
                eps=(eps/max_v)/max_v;
            }
        }
        const float inverse=rsqrtf(total/%(width)d.0f+eps);
        #pragma unroll
        for (int j=0;j<%(items)d;++j) {
            const int i=tid+j*%(threads)d;
            if (i<%(width)d) y[row*%(width)d+i]=out0_type(values[j]*inverse*float(weight[i]));
        }
    }
    ''' % dict(width=width, threads=threads, groups=threads//32, items=items, epsilon=float(epsilon))

    launch = r'''
    const long long rows = in0->num / %(width)d;
    if (rows) {
        hip_residual_rms_norm<<<rows,%(threads)d>>>(in0_p,in1_p,in2_p,out0_p);
        CHECK(hipGetLastError() == hipSuccess);
    }
    ''' % dict(width=width, threads=threads)
    if not packed:
        return scalar + launch
    return scalar + _packed_residual_source(width, epsilon, 8 if width % 8 == 0 else 4)


def _packed_residual_source(width, epsilon, pack):
    # One wave64 reduction per 64 threads and one barrier for the block.
    # Retain the narrow-rounded residual in registers through the reduction.
    return r'''
    __global__ __launch_bounds__(256) static void hip_packed_residual_rms_norm(const in0_type* a,
            const in1_type* weight, const in2_type* b, out0_type* y) {
        constexpr int width = %(width)d;
        constexpr int threads = 256;
        constexpr int pack = %(pack)d;
        constexpr int alignment = pack * sizeof(in0_type);
        constexpr int groups = threads / 64;
        constexpr int items = (width / pack + threads - 1) / threads;
        const long long base = (long long)blockIdx.x * width;
        const int tid = threadIdx.x, lane = tid & 63;
        __shared__ float sums[groups];
        float values[items][pack];
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = (tid + j * threads) * pack;
            alignas(alignment) in0_type left[pack], right[pack];
            if (i < width) {
                __builtin_memcpy(left, __builtin_assume_aligned(a + base + i, alignment), sizeof(left));
                __builtin_memcpy(right, __builtin_assume_aligned(b + base + i, alignment), sizeof(right));
            }
            #pragma unroll
            for (int k = 0; k < pack; ++k) {
                float value = 0.f;
                if (i < width) value = float(in0_type(float(left[k]) + float(right[k])));
                values[j][k] = value;
                sum += value * value;
            }
        }
        for (int offset = 32; offset; offset >>= 1) sum += __shfl_down(sum, offset, 64);
        if (lane == 0) sums[tid / 64] = sum;
        __syncthreads();
        sum = sums[0];
        #pragma unroll
        for (int g = 1; g < groups; ++g) sum += sums[g];
        float eps = %(epsilon).9ef;
        if (!isfinite(sum)) {
            __syncthreads();
            float max_abs = 0.f;
            #pragma unroll
            for (int j = 0; j < items; ++j)
                #pragma unroll
                for (int k = 0; k < pack; ++k)
                    max_abs = fmaxf(max_abs, fabsf(values[j][k]));
            for (int offset = 32; offset; offset >>= 1)
                max_abs = fmaxf(max_abs, __shfl_down(max_abs, offset, 64));
            if (lane == 0) sums[tid / 64] = max_abs;
            __syncthreads();
            max_abs = sums[0];
            #pragma unroll
            for (int g = 1; g < groups; ++g) max_abs = fmaxf(max_abs, sums[g]);
            if (isfinite(max_abs) && max_abs > 0.f) {
                __syncthreads();
                sum = 0.f;
                #pragma unroll
                for (int j = 0; j < items; ++j)
                    #pragma unroll
                    for (int k = 0; k < pack; ++k) {
                        values[j][k] /= max_abs;
                        sum += values[j][k] * values[j][k];
                    }
                for (int offset = 32; offset; offset >>= 1) sum += __shfl_down(sum, offset, 64);
                if (lane == 0) sums[tid / 64] = sum;
                __syncthreads();
                sum = sums[0];
                #pragma unroll
                for (int g = 1; g < groups; ++g) sum += sums[g];
                eps = (eps / max_abs) / max_abs;
            }
        }
        const float inverse = rsqrtf(sum / width + eps);
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = (tid + j * threads) * pack;
            if (i < width) {
                alignas(alignment) in1_type scale[pack];
                alignas(alignment) out0_type output[pack];
                __builtin_memcpy(scale, __builtin_assume_aligned(weight + i, alignment), sizeof(scale));
                #pragma unroll
                for (int k = 0; k < pack; ++k)
                    output[k] = out0_type(values[j][k] * inverse * float(scale[k]));
                __builtin_memcpy(__builtin_assume_aligned(y + base + i, alignment), output, sizeof(output));
            }
        }
    }
    const long long rows = in0->num / %(width)d;
    if (rows) {
        constexpr unsigned alignment = %(pack)d * sizeof(in0_type);
        const auto addresses = reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)
                             | reinterpret_cast<uintptr_t>(in2_p) | reinterpret_cast<uintptr_t>(out0_p);
        if ((addresses & (alignment - 1)) == 0)
            hip_packed_residual_rms_norm<<<rows,256>>>(in0_p,in1_p,in2_p,out0_p);
        else
            hip_residual_rms_norm<<<rows,256>>>(in0_p,in1_p,in2_p,out0_p);
        CHECK(hipGetLastError() == hipSuccess);
    }
    ''' % dict(width=width, epsilon=float(epsilon), pack=pack)


def _use_packed_residual(a, weight, b, width):
    # A 16-byte pack provides coalesced reads and writes for wide narrow rows.
    if (width < 1024 or width > 4096 or width % 4 or a.numel() // width < 256
            or dtype_name(a.dtype) not in ('float16', 'bfloat16') or weight.dtype != a.dtype):
        return False
    backend, device = jt.core.dispatch_context([a, weight, b])
    if backend != 'rocm' or device < 0:
        return False
    from .triton_causal import _device_arch
    return _device_arch(device) == 'gfx928'


def rms_norm_single_round(x, weight, epsilon=1e-6, weight_offset=0.0):
    if not supports_single_round(x, weight, epsilon, weight_offset):
        return None
    residual = _residual_operands(x) if weight_offset == 0.0 else None
    if residual is not None:
        width = int(x.shape[-1])
        threads = 32
        while threads < min(width,256): threads *= 2
        a, b = residual
        packed = _use_packed_residual(a, weight, b, width)
        header = '#include <hip/hip_runtime.h>'
        if packed:
            header += '\n#include <cstdint>'
        return _stop_grad_outputs(jt.code(x.shape, x.dtype, [a, weight, b],
            cuda_header=header,
            cuda_src=_residual_source(width, threads, float(epsilon), packed)))
    return _rms_norm(x, weight, epsilon, single_round=True, weight_offset=weight_offset)


def rms_norm_gated(x, weight, gate, epsilon=1e-6):
    if not supports_gated(x, weight, gate, epsilon):
        return None
    return _rms_norm(x, weight, epsilon, single_round=False, weight_offset=0.0, gate=gate)


def _rms_norm(x, weight, epsilon, *, single_round, weight_offset, gate=None):
    width = int(x.shape[-1])
    threads = 1
    while threads < min(width, 256):
        threads *= 2
    inputs = [x, weight] if gate is None else [x, weight, gate]
    source = _source(width, threads, float(epsilon), single_round, float(weight_offset), gate is not None)
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, inputs,
        cuda_header='#include <hip/hip_runtime.h>', cuda_src=source))


def supports_weightless(x, epsilon=1e-6):
    return _row_contract(x, epsilon) and not _output_requires_grad(x)


def rms_norm_weightless(x, epsilon=1e-6):
    return _stop_grad_outputs(_forward(x, None, None, None, epsilon)[0])


def supports_add(x, residual, weight, epsilon=1e-6):
    return (_row_contract(x, epsilon) and _residual_contract(x, residual)
            and not _output_requires_grad(x, residual, weight)
            and (weight is None or _affine_contract(x, weight, (dtype_name(x.dtype),))))


def add_rms_norm(x, residual, weight, epsilon=1e-6):
    return _stop_grad_outputs(_forward(x, weight, None, residual, epsilon, round_norm=True))


def add_rms_norm_single_round(x, residual, weight, epsilon=1e-6):
    return _stop_grad_outputs(_forward(x, weight, None, residual, epsilon))


def supports_multihead(x, weight, scale=None, min_norm=1e-12):
    return (_row_contract(x, min_norm) and x.ndim >= 2 and x.shape[-1] <= 4096
            and dtype_name(x.dtype) == 'bfloat16' and isinstance(weight, jt.Var)
            and dtype_name(weight.dtype) == 'float32' and tuple(weight.shape) == tuple(x.shape[-2:])
            and not _output_requires_grad(x, weight)
            and (scale is None or type(scale) in (int, float) and abs(scale) < 3.402823466e38))


def multihead_rms_norm(x, weight, scale=None, min_norm=1e-12):
    if scale is None:
        scale = math.sqrt(x.shape[-1])
    return _stop_grad_outputs(_forward(x, weight, None, None, min_norm,
                                      multihead=(int(x.shape[-2]), float(scale)))[0])
