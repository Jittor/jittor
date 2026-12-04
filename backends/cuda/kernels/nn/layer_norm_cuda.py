"""CUDA inference fast path for :func:`jittor.nn.layer_norm`."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import functools
import os

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import backend_op, dispatch_context, native_rule, optional_kernel


_CUDA_EAGER_LN = getattr(jt.core, "_cuda_eager_layer_norm", None)
_BACKEND_LAYER_NORM = backend_op("layer_norm")
_ORIGINAL_JT_CODE = jt.code


def _is_zero_bias(bias):
    if bias is None:
        return True
    if isinstance(bias, (int, float)) and not isinstance(bias, bool):
        return float(bias) == 0.0
    return False


def _is_one_weight(weight):
    if weight is None:
        return True
    if isinstance(weight, (int, float)) and not isinstance(weight, bool):
        return float(weight) == 1.0
    return False


@native_rule("layer_norm_inference")
def _supports_layer_norm_inference(
        x, normalized_shape, weight, bias, eps, *, allow_bfloat16=True, ignore_consumer=None):
    if _output_requires_grad(x, weight, bias):
        return False
    input_dtype = _jittor_dtype_name(x.dtype)
    if len(normalized_shape) != 1 or input_dtype not in ("float16", "bfloat16", "float32"):
        return False
    hidden = int(normalized_shape[0])
    w_is_var = isinstance(weight, jt.Var)
    b_is_var = isinstance(bias, jt.Var)
    var_affine = w_is_var and (b_is_var or _is_zero_bias(bias))
    scalar_affine = not w_is_var and not b_is_var
    if not var_affine:
        if not scalar_affine or os.environ.get("JITTOR_LAYERNORM_SCALAR_FAST", "1") == "0":
            return False
    if input_dtype == "bfloat16" and not allow_bfloat16:
        # Uniform bfloat16 runs through precompiled FastLayerNormOp; mixed
        # bfloat16 input + float32 affine remains opt-in via allow_bfloat16=True.
        if w_is_var and _jittor_dtype_name(weight.dtype) != "bfloat16":
            return False
        if b_is_var and _jittor_dtype_name(bias.dtype) != "bfloat16":
            return False
    if int(x.shape[-1]) != hidden:
        return False
    if w_is_var and int(weight.numel()) != hidden:
        return False
    if b_is_var and int(bias.numel()) != hidden:
        return False
    return True


#: Rows at most this wide go a warp each, when there are at least this many
#: of them; see `_warp_rows_source`. Fewer rows leave the device mostly idle
#: at eight a block: BERT inference's 128 x 768 took 4.7 us that way, 3.4 a
#: block per row.
_WARP_ROW_LIMIT = 1024
_WARP_ROWS_MIN = 1024


def _warp_rows(x, hidden):
    return hidden <= _WARP_ROW_LIMIT and int(x.numel()) // hidden >= _WARP_ROWS_MIN


@functools.lru_cache(maxsize=256)
def _warp_rows_source(hidden, affine):
    """A warp per row: the row in registers, both reductions by shuffles.

    The block-per-row kernel below gives a 320-wide row -- a Stable Diffusion
    transformer's -- 128 threads with two or three values each and four block
    barriers, and an SD1.5 sampling step spent 7.6 us a call on it, PyTorch
    4. A warp per row needs no shared memory and no barrier. The double-
    precision pass for a row whose float sums overflow is kept, warp-wide.

    `affine` is (args, float expression, double expression) of the scale and
    offset of element `j`.
    """
    args, scale_f, scale_d = affine
    per = -(-hidden // 32)
    return f"""
    __device__ __forceinline__ float jt_ln_allsum(float v) {{
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }}
    __device__ __forceinline__ double jt_ln_allsum_double(double v) {{
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }}
    __global__ static void kernel_warp_rows(in0_type* x, {args}out0_type* y, long long rows, double eps) {{
        long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        int lane = threadIdx.x & 31;
        if (row >= rows) return;
        const in0_type* xr = x + row * {hidden};
        out0_type* yr = y + row * {hidden};
        float cache[{per}];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            cache[i] = j < {hidden} ? static_cast<float>(xr[j]) : 0.0f;
            sum += cache[i];
        }}
        sum = jt_ln_allsum(sum);
        bool use_double = !isfinite(sum);
        float mean = sum / {hidden}, inv_std = 0.0f;
        if (!use_double) {{
            float var = 0.0f;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                float d = cache[i] - mean;
                if (lane + i * 32 < {hidden}) var += d * d;
            }}
            var = jt_ln_allsum(var);
            use_double = !isfinite(var);
            inv_std = rsqrtf(var / {hidden} + static_cast<float>(eps));
        }}
        if (use_double) {{
            double dsum = 0.0;
            for (int j = lane; j < {hidden}; j += 32) dsum += static_cast<double>(xr[j]);
            double dmean = jt_ln_allsum_double(dsum) / {hidden};
            double dvar = 0.0;
            for (int j = lane; j < {hidden}; j += 32) {{
                double d = static_cast<double>(xr[j]) - dmean;
                dvar += d * d;
            }}
            double dinv = 1.0 / sqrt(jt_ln_allsum_double(dvar) / {hidden} + eps);
            for (int j = lane; j < {hidden}; j += 32)
                yr[j] = out0_type((static_cast<double>(xr[j]) - dmean) * dinv {scale_d});
            return;
        }}
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            if (j < {hidden}) yr[j] = out0_type((cache[i] - mean) * inv_std {scale_f});
        }}
    }}
    """


@functools.lru_cache(maxsize=256)
def _warp_rows_launch(hidden, pointers):
    return f"""
    double eps = data["eps"];
    long long rows = in0->num / {hidden};
    kernel_warp_rows<<<(unsigned)((rows + 7) / 8), 256>>>({pointers}, rows, eps);
    """


def _ln_vec_threads(hidden, elem_per_vec):
    if hidden % elem_per_vec != 0:
        return 0, 128, 4
    vec_n = hidden // elem_per_vec
    threads = 32
    while threads < min(vec_n, 256):
        threads *= 2
    return vec_n, threads, threads // 32


@functools.lru_cache(maxsize=256)
def _block_rows_source_scalar(hidden, offset_literal, scale_literal):
    # Formatted once per configuration: the source is a pure function
    # of these, and a BERT-base forward built it 25 times.
    vec2_n, vec2_t, vec2_w = _ln_vec_threads(hidden, 8)
    vec4_n, vec4_t, vec4_w = _ln_vec_threads(hidden, 4)
    return f"""
            __device__ __forceinline__ float warp_sum(float value) {{
                for (int offset = 16; offset > 0; offset >>= 1)
                    value += __shfl_down_sync(0xffffffff, value, offset);
                return value;
            }}
            __device__ __forceinline__ double warp_sum_double(double value) {{
                for (int offset = 16; offset > 0; offset >>= 1)
                    value += __shfl_down_sync(0xffffffff, value, offset);
                return value;
            }}
            __global__ __launch_bounds__({vec2_t}) static void kernel_vec2b(
                    const in0_type* __restrict__ x, out0_type* __restrict__ y, double eps) {{
                if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && {vec2_n} > 0) {{
                    constexpr int kVecN = {vec2_n};
                    constexpr int kThreads = {vec2_t};
                    constexpr int kWarps = {vec2_w};
                    constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
                    constexpr bool kVecCache = kVecPer <= 4;
                    long long row = blockIdx.x;
                    int tid = threadIdx.x;
                    int lane = tid & 31;
                    int warp = tid >> 5;
                    __shared__ float warp_buf[kWarps];
                    __shared__ float mean_shared, inv_std_shared;
                    __shared__ double warp_double_buf[kWarps];
                    __shared__ double mean_double_shared, inv_std_double_shared;
                    __shared__ int use_double;
                    const uint4* x8 = reinterpret_cast<const uint4*>(x + row * {hidden}LL);
                    uint4* y8 = reinterpret_cast<uint4*>(y + row * {hidden}LL);
                    uint4 cache[kVecCache ? (kVecPer > 0 ? kVecPer : 1) : 1];
                    float sum = 0.0f;
                    if (kVecCache) {{
                        #pragma unroll
                        for (int i = 0; i < kVecPer; ++i) {{
                            int v = tid + i * kThreads;
                            if (v < kVecN) {{
                                uint4 raw = x8[v];
                                cache[i] = raw;
                                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) sum += static_cast<float>(vp[k]);
                            }}
                        }}
                    }} else {{
                        for (int v = tid; v < kVecN; v += kThreads) {{
                            uint4 raw = x8[v];
                            const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) sum += static_cast<float>(vp[k]);
                        }}
                    }}
                    sum = warp_sum(sum);
                    if (lane == 0) warp_buf[warp] = sum;
                    __syncthreads();
                    if (warp == 0) {{
                        float total = lane < kWarps ? warp_buf[lane] : 0.0f;
                        total = warp_sum(total);
                        if (lane == 0) {{
                            use_double = !isfinite(total);
                            if (!use_double) mean_shared = total / {hidden}.0f;
                        }}
                    }}
                    __syncthreads();
                    if (!use_double) {{
                        float mean = mean_shared;
                        float var = 0.0f;
                        if (kVecCache) {{
                            #pragma unroll
                            for (int i = 0; i < kVecPer; ++i) {{
                                int v = tid + i * kThreads;
                                if (v < kVecN) {{
                                    uint4 raw = cache[i];
                                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                                    #pragma unroll
                                    for (int k = 0; k < 8; ++k) {{
                                        float d = static_cast<float>(vp[k]) - mean;
                                        var += d * d;
                                    }}
                                }}
                            }}
                        }} else {{
                            for (int v = tid; v < kVecN; v += kThreads) {{
                                uint4 raw = x8[v];
                                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {{
                                    float d = static_cast<float>(vp[k]) - mean;
                                    var += d * d;
                                }}
                            }}
                        }}
                        var = warp_sum(var);
                        if (lane == 0) warp_buf[warp] = var;
                        __syncthreads();
                        if (warp == 0) {{
                            float total = lane < kWarps ? warp_buf[lane] : 0.0f;
                            total = warp_sum(total);
                            if (lane == 0) {{
                                use_double = !isfinite(total);
                                if (!use_double)
                                    inv_std_shared = rsqrtf(total / {hidden}.0f + static_cast<float>(eps));
                            }}
                        }}
                        __syncthreads();
                    }}
                    if (use_double) {{
                        double double_sum = 0.0;
                        for (int j = tid; j < {hidden}; j += kThreads)
                            double_sum += static_cast<double>(x[row * {hidden}LL + j]);
                        double_sum = warp_sum_double(double_sum);
                        if (lane == 0) warp_double_buf[warp] = double_sum;
                        __syncthreads();
                        if (warp == 0) {{
                            double total = lane < kWarps ? warp_double_buf[lane] : 0.0;
                            total = warp_sum_double(total);
                            if (lane == 0) mean_double_shared = total / {hidden}.0;
                        }}
                        __syncthreads();
                        double dm = mean_double_shared, dvar = 0.0;
                        for (int j = tid; j < {hidden}; j += kThreads) {{
                            double d = static_cast<double>(x[row * {hidden}LL + j]) - dm;
                            dvar += d * d;
                        }}
                        dvar = warp_sum_double(dvar);
                        if (lane == 0) warp_double_buf[warp] = dvar;
                        __syncthreads();
                        if (warp == 0) {{
                            double total = lane < kWarps ? warp_double_buf[lane] : 0.0;
                            total = warp_sum_double(total);
                            if (lane == 0) inv_std_double_shared = 1.0 / sqrt(total / {hidden}.0 + eps);
                        }}
                        __syncthreads();
                        double dinv = inv_std_double_shared;
                        for (int j = tid; j < {hidden}; j += kThreads)
                            y[row * {hidden}LL + j] = out0_type(
                                (static_cast<double>(x[row * {hidden}LL + j]) - dm)
                                * dinv * {scale_literal} + {offset_literal});
                    }} else {{
                        float mean = mean_shared, inv_std = inv_std_shared;
                        if (kVecCache) {{
                            #pragma unroll
                            for (int i = 0; i < kVecPer; ++i) {{
                                int v = tid + i * kThreads;
                                if (v < kVecN) {{
                                    uint4 raw = cache[i];
                                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                                    uint4 outraw;
                                    out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                                    #pragma unroll
                                    for (int k = 0; k < 8; ++k)
                                        op[k] = out0_type((static_cast<float>(vp[k]) - mean) * inv_std * {scale_literal} + {offset_literal});
                                    y8[v] = outraw;
                                }}
                            }}
                        }} else {{
                            for (int v = tid; v < kVecN; v += kThreads) {{
                                uint4 raw = x8[v];
                                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                                uint4 outraw;
                                out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k)
                                    op[k] = out0_type((static_cast<float>(vp[k]) - mean) * inv_std * {scale_literal} + {offset_literal});
                                y8[v] = outraw;
                            }}
                        }}
                    }}
                }}
            }}
            __global__ __launch_bounds__({vec4_t}) static void kernel_vec4b(
                    const in0_type* __restrict__ x, out0_type* __restrict__ y, double eps) {{
                if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && {vec4_n} > 0) {{
                    constexpr int kVecN = {vec4_n};
                    constexpr int kThreads = {vec4_t};
                    constexpr int kWarps = {vec4_w};
                    constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
                    constexpr bool kVecCache = kVecPer <= 4;
                    long long row = blockIdx.x;
                    int tid = threadIdx.x;
                    int lane = tid & 31;
                    int warp = tid >> 5;
                    __shared__ float warp_buf[kWarps];
                    __shared__ float mean_shared, inv_std_shared;
                    __shared__ double warp_double_buf[kWarps];
                    __shared__ double mean_double_shared, inv_std_double_shared;
                    __shared__ int use_double;
                    const float4* x4 = reinterpret_cast<const float4*>(x + row * {hidden}LL);
                    float4* y4 = reinterpret_cast<float4*>(y + row * {hidden}LL);
                    float4 cache[kVecCache ? (kVecPer > 0 ? kVecPer : 1) : 1];
                    float sum = 0.0f;
                    if (kVecCache) {{
                        #pragma unroll
                        for (int i = 0; i < kVecPer; ++i) {{
                            int v = tid + i * kThreads;
                            if (v < kVecN) {{
                                float4 val = x4[v];
                                cache[i] = val;
                                sum += val.x + val.y + val.z + val.w;
                            }}
                        }}
                    }} else {{
                        for (int v = tid; v < kVecN; v += kThreads) {{
                            float4 val = x4[v];
                            sum += val.x + val.y + val.z + val.w;
                        }}
                    }}
                    sum = warp_sum(sum);
                    if (lane == 0) warp_buf[warp] = sum;
                    __syncthreads();
                    if (warp == 0) {{
                        float total = lane < kWarps ? warp_buf[lane] : 0.0f;
                        total = warp_sum(total);
                        if (lane == 0) {{
                            use_double = !isfinite(total);
                            if (!use_double) mean_shared = total / {hidden}.0f;
                        }}
                    }}
                    __syncthreads();
                    if (!use_double) {{
                        float mean = mean_shared;
                        float var = 0.0f;
                        if (kVecCache) {{
                            #pragma unroll
                            for (int i = 0; i < kVecPer; ++i) {{
                                int v = tid + i * kThreads;
                                if (v < kVecN) {{
                                    float4 val = cache[i];
                                    float dx = val.x - mean, dy = val.y - mean, dz = val.z - mean, dw = val.w - mean;
                                    var += dx * dx + dy * dy + dz * dz + dw * dw;
                                }}
                            }}
                        }} else {{
                            for (int v = tid; v < kVecN; v += kThreads) {{
                                float4 val = x4[v];
                                float dx = val.x - mean, dy = val.y - mean, dz = val.z - mean, dw = val.w - mean;
                                var += dx * dx + dy * dy + dz * dz + dw * dw;
                            }}
                        }}
                        var = warp_sum(var);
                        if (lane == 0) warp_buf[warp] = var;
                        __syncthreads();
                        if (warp == 0) {{
                            float total = lane < kWarps ? warp_buf[lane] : 0.0f;
                            total = warp_sum(total);
                            if (lane == 0) {{
                                use_double = !isfinite(total);
                                if (!use_double)
                                    inv_std_shared = rsqrtf(total / {hidden}.0f + static_cast<float>(eps));
                            }}
                        }}
                        __syncthreads();
                    }}
                    if (use_double) {{
                        double double_sum = 0.0;
                        for (int j = tid; j < {hidden}; j += kThreads)
                            double_sum += static_cast<double>(x[row * {hidden}LL + j]);
                        double_sum = warp_sum_double(double_sum);
                        if (lane == 0) warp_double_buf[warp] = double_sum;
                        __syncthreads();
                        if (warp == 0) {{
                            double total = lane < kWarps ? warp_double_buf[lane] : 0.0;
                            total = warp_sum_double(total);
                            if (lane == 0) mean_double_shared = total / {hidden}.0;
                        }}
                        __syncthreads();
                        double dm = mean_double_shared, dvar = 0.0;
                        for (int j = tid; j < {hidden}; j += kThreads) {{
                            double d = static_cast<double>(x[row * {hidden}LL + j]) - dm;
                            dvar += d * d;
                        }}
                        dvar = warp_sum_double(dvar);
                        if (lane == 0) warp_double_buf[warp] = dvar;
                        __syncthreads();
                        if (warp == 0) {{
                            double total = lane < kWarps ? warp_double_buf[lane] : 0.0;
                            total = warp_sum_double(total);
                            if (lane == 0) inv_std_double_shared = 1.0 / sqrt(total / {hidden}.0 + eps);
                        }}
                        __syncthreads();
                        double dinv = inv_std_double_shared;
                        for (int j = tid; j < {hidden}; j += kThreads)
                            y[row * {hidden}LL + j] = out0_type(
                                (static_cast<double>(x[row * {hidden}LL + j]) - dm)
                                * dinv * {scale_literal} + {offset_literal});
                    }} else {{
                        float mean = mean_shared, inv_std = inv_std_shared;
                        if (kVecCache) {{
                            #pragma unroll
                            for (int i = 0; i < kVecPer; ++i) {{
                                int v = tid + i * kThreads;
                                if (v < kVecN) {{
                                    float4 val = cache[i];
                                    float4 outv;
                                    outv.x = (val.x - mean) * inv_std * {scale_literal} + {offset_literal};
                                    outv.y = (val.y - mean) * inv_std * {scale_literal} + {offset_literal};
                                    outv.z = (val.z - mean) * inv_std * {scale_literal} + {offset_literal};
                                    outv.w = (val.w - mean) * inv_std * {scale_literal} + {offset_literal};
                                    y4[v] = outv;
                                }}
                            }}
                        }} else {{
                            for (int v = tid; v < kVecN; v += kThreads) {{
                                float4 val = x4[v];
                                float4 outv;
                                outv.x = (val.x - mean) * inv_std * {scale_literal} + {offset_literal};
                                outv.y = (val.y - mean) * inv_std * {scale_literal} + {offset_literal};
                                outv.z = (val.z - mean) * inv_std * {scale_literal} + {offset_literal};
                                outv.w = (val.w - mean) * inv_std * {scale_literal} + {offset_literal};
                                y4[v] = outv;
                            }}
                        }}
                    }}
                }}
            }}
            __global__ static void kernel(
                    in0_type* x, out0_type* y, int hidden, double eps) {{
                int row = blockIdx.x;
                int tid = threadIdx.x;
                int lane = tid & 31;
                int warp = tid >> 5;
                __shared__ float warp_buf[4];
                __shared__ float mean_shared;
                __shared__ float inv_std_shared;
                __shared__ double warp_double_buf[4];
                __shared__ double mean_double_shared;
                __shared__ double inv_std_double_shared;
                __shared__ int use_double;
                // Row kept in registers; see the affine kernel below.
                constexpr int kPer = ({hidden} + 127) / 128;
                constexpr bool kCache = kPer <= 8;
                float cache[kCache ? kPer : 1];
                float sum = 0.0f;
                if (kCache) {{
                    int i = 0;
                    for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                        cache[i] = static_cast<float>(x[row * hidden + j]);
                        sum += cache[i];
                    }}
                }} else {{
                    for (int j = tid; j < hidden; j += blockDim.x)
                        sum += static_cast<float>(x[row * hidden + j]);
                }}
                sum = warp_sum(sum);
                if (lane == 0) warp_buf[warp] = sum;
                __syncthreads();
                if (warp == 0) {{
                    float total = lane < 4 ? warp_buf[lane] : 0.0f;
                    total = warp_sum(total);
                    if (lane == 0) {{
                        use_double = !isfinite(total);
                        if (!use_double) mean_shared = total / hidden;
                    }}
                }}
                __syncthreads();
                if (!use_double) {{
                    float mean = mean_shared;
                    float var = 0.0f;
                    if (kCache) {{
                        int i = 0;
                        for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                            float d = cache[i] - mean;
                            var += d * d;
                        }}
                    }} else {{
                        for (int j = tid; j < hidden; j += blockDim.x) {{
                            float d = static_cast<float>(
                                x[row * hidden + j]) - mean;
                            var += d * d;
                        }}
                    }}
                    var = warp_sum(var);
                    if (lane == 0) warp_buf[warp] = var;
                    __syncthreads();
                    if (warp == 0) {{
                        float total = lane < 4 ? warp_buf[lane] : 0.0f;
                        total = warp_sum(total);
                        if (lane == 0) {{
                            use_double = !isfinite(total);
                            if (!use_double)
                                inv_std_shared = rsqrtf(
                                    total / hidden + static_cast<float>(eps));
                        }}
                    }}
                    __syncthreads();
                }}
                if (use_double) {{
                    double double_sum = 0.0;
                    for (int j = tid; j < hidden; j += blockDim.x)
                        double_sum += static_cast<double>(
                            x[row * hidden + j]);
                    double_sum = warp_sum_double(double_sum);
                    if (lane == 0) warp_double_buf[warp] = double_sum;
                    __syncthreads();
                    if (warp == 0) {{
                        double total = lane < 4 ? warp_double_buf[lane] : 0.0;
                        total = warp_sum_double(total);
                        if (lane == 0)
                            mean_double_shared = total / hidden;
                    }}
                    __syncthreads();
                    double double_mean = mean_double_shared;
                    double double_var = 0.0;
                    for (int j = tid; j < hidden; j += blockDim.x) {{
                        double d = static_cast<double>(
                            x[row * hidden + j]) - double_mean;
                        double_var += d * d;
                    }}
                    double_var = warp_sum_double(double_var);
                    if (lane == 0) warp_double_buf[warp] = double_var;
                    __syncthreads();
                    if (warp == 0) {{
                        double total = lane < 4 ? warp_double_buf[lane] : 0.0;
                        total = warp_sum_double(total);
                        if (lane == 0)
                            inv_std_double_shared = 1.0 / sqrt(
                                total / hidden + eps);
                    }}
                    __syncthreads();
                    double double_inv_std = inv_std_double_shared;
                    for (int j = tid; j < hidden; j += blockDim.x)
                        y[row * hidden + j] = out0_type(
                            (static_cast<double>(x[row * hidden + j])
                             - double_mean)
                            * double_inv_std * {scale_literal}
                            + {offset_literal});
                }} else {{
                    float mean = mean_shared;
                    float inv_std = inv_std_shared;
                    int i = 0;
                    for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                        float xv = kCache ? cache[i]
                                          : static_cast<float>(x[row * hidden + j]);
                        y[row * hidden + j] = out0_type(
                            (xv - mean) * inv_std * {scale_literal}
                            + {offset_literal});
                    }}
                }}
            }}
            double eps = data["eps"];
            long long rows = in0->num / {hidden};
            if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && {vec2_n} > 0
                    && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {{
                kernel_vec2b<<<(unsigned)rows, {vec2_t}>>>(in0_p, out0_p, eps);
            }} else if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && {vec4_n} > 0
                    && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {{
                kernel_vec4b<<<(unsigned)rows, {vec4_t}>>>(in0_p, out0_p, eps);
            }} else {{
                kernel<<<(unsigned)rows, 128>>>(in0_p, out0_p, {hidden}, eps);
            }}
            """


@functools.lru_cache(maxsize=256)
def _block_rows_source(hidden, has_bias=True, offset_literal="0.0f", offset_value=0.0):
    # Formatted once per configuration: the source is a pure function
    # of these, and a BERT-base forward built it 25 times.
    bias_param = ", in2_type* bias" if has_bias else ""
    bias_arg = "in2_p, " if has_bias else ""
    offset_d = "static_cast<double>(bias[j])" if has_bias else repr(offset_value)
    offset_f = "static_cast<float>(bias[j])" if has_bias else offset_literal
    vec2_n, vec2_t, vec2_w = _ln_vec_threads(hidden, 8)
    vec4_n, vec4_t, vec4_w = _ln_vec_threads(hidden, 4)
    bias_vec2_load = (
        "bool b_vec2 = (sizeof(in2_type) == 2) && ((((size_t)bias) & 15u) == 0);"
        " bool b_vec4 = (sizeof(in2_type) == 4) && ((((size_t)bias) & 15u) == 0);"
        " const uint4* b8 = b_vec2 ? reinterpret_cast<const uint4*>(bias) : nullptr;"
        " const float4* b4 = b_vec4 ? reinterpret_cast<const float4*>(bias) : nullptr;"
        if has_bias else ""
    )
    bias_vec2_val = (
        "float bvals[8];\n"
        " if (b_vec2) {\n"
        " uint4 braw = b8[v]; const in2_type* bp = reinterpret_cast<const in2_type*>(&braw);\n"
        "#pragma unroll\n"
        " for (int k = 0; k < 8; ++k) bvals[k] = static_cast<float>(bp[k]);\n"
        " } else if (b_vec4) {\n"
        " float4 b0 = b4[v * 2], b1 = b4[v * 2 + 1];\n"
        " bvals[0] = b0.x; bvals[1] = b0.y; bvals[2] = b0.z; bvals[3] = b0.w;\n"
        " bvals[4] = b1.x; bvals[5] = b1.y; bvals[6] = b1.z; bvals[7] = b1.w;\n"
        " } else {\n"
        "#pragma unroll\n"
        " for (int k = 0; k < 8; ++k) bvals[k] = static_cast<float>(bias[v * 8 + k]);\n"
        " }\n"
        if has_bias else ""
    )
    bias_vec2_k = (
        "bvals[k]"
        if has_bias else offset_literal
    )
    bias_vec4_load = (
        "bool b_vec = (sizeof(in2_type) == 4) && ((((size_t)bias) & 15u) == 0);"
        " const float4* b4 = b_vec ? reinterpret_cast<const float4*>(bias) : nullptr;"
        if has_bias else ""
    )
    bias_vec4_val = (
        "float4 bv = b_vec ? b4[v] : make_float4("
        "static_cast<float>(bias[v*4]), static_cast<float>(bias[v*4+1]),"
        " static_cast<float>(bias[v*4+2]), static_cast<float>(bias[v*4+3]));"
        if has_bias else f"float4 bv = make_float4({offset_literal}, {offset_literal}, {offset_literal}, {offset_literal});"
    )
    reductions = "".join(f"""
        __device__ __forceinline__ {dtype} warp_sum_{dtype}({dtype} value) {{
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            return value;
        }}
        __device__ __forceinline__ {dtype} block_sum(
                {dtype} value, {dtype}* scratch, int lane, int warp) {{
            value = warp_sum_{dtype}(value);
            if (lane == 0) scratch[warp] = value;
            __syncthreads();
            return (scratch[0] + scratch[2]) + (scratch[1] + scratch[3]);
        }}
        __device__ __forceinline__ {dtype} block_sum_n(
                {dtype} value, {dtype}* scratch, int lane, int warp, int kWarps) {{
            value = warp_sum_{dtype}(value);
            if (kWarps == 1) {{
                return __shfl_sync(0xffffffff, value, 0);
            }}
            if (lane == 0) scratch[warp] = value;
            __syncthreads();
            if (warp == 0) {{
                {dtype} total = lane < kWarps ? scratch[lane] : ({dtype})0;
                total = warp_sum_{dtype}(total);
                if (lane == 0) scratch[0] = total;
            }}
            __syncthreads();
            return scratch[0];
        }}
    """ for dtype in ("float", "double"))
    return f"""
        {reductions}
        __global__ __launch_bounds__({vec2_t}) static void kernel_vec2b(
                const in0_type* __restrict__ x, const in1_type* __restrict__ weight{bias_param},
                out0_type* __restrict__ y, double eps) {{
            if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && {vec2_n} > 0) {{
                constexpr int kVecN = {vec2_n};
                constexpr int kThreads = {vec2_t};
                constexpr int kWarps = {vec2_w};
                constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
                constexpr bool kVecCache = kVecPer <= 4;
                long long row = blockIdx.x;
                int tid = threadIdx.x;
                int lane = tid & 31;
                int warp = tid >> 5;
                __shared__ float sum_scratch[kWarps], variance_scratch[kWarps];
                __shared__ double double_sum_scratch[kWarps], double_variance_scratch[kWarps];
                const uint4* x8 = reinterpret_cast<const uint4*>(x + row * {hidden}LL);
                uint4* y8 = reinterpret_cast<uint4*>(y + row * {hidden}LL);
                uint4 cache[kVecCache ? (kVecPer > 0 ? kVecPer : 1) : 1];
                float sum = 0.0f;
                if (kVecCache) {{
                    #pragma unroll
                    for (int i = 0; i < kVecPer; ++i) {{
                        int v = tid + i * kThreads;
                        if (v < kVecN) {{
                            uint4 raw = x8[v];
                            cache[i] = raw;
                            const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) sum += static_cast<float>(vp[k]);
                        }}
                    }}
                }} else {{
                    for (int v = tid; v < kVecN; v += kThreads) {{
                        uint4 raw = x8[v];
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) sum += static_cast<float>(vp[k]);
                    }}
                }}
                sum = block_sum_n(sum, sum_scratch, lane, warp, kWarps);
                float mean = sum / {hidden}.0f;
                float inv_std = 0.0f;
                bool use_double = !isfinite(sum);
                if (!use_double) {{
                    float var = 0.0f;
                    if (kVecCache) {{
                        #pragma unroll
                        for (int i = 0; i < kVecPer; ++i) {{
                            int v = tid + i * kThreads;
                            if (v < kVecN) {{
                                uint4 raw = cache[i];
                                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {{
                                    float d = static_cast<float>(vp[k]) - mean;
                                    var += d * d;
                                }}
                            }}
                        }}
                    }} else {{
                        for (int v = tid; v < kVecN; v += kThreads) {{
                            uint4 raw = x8[v];
                            const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {{
                                float d = static_cast<float>(vp[k]) - mean;
                                var += d * d;
                            }}
                        }}
                    }}
                    var = block_sum_n(var, variance_scratch, lane, warp, kWarps);
                    use_double = !isfinite(var);
                    inv_std = rsqrtf(var / {hidden}.0f + static_cast<float>(eps));
                }}
                if (use_double) {{
                    double dsum = 0.0;
                    for (int j = tid; j < {hidden}; j += kThreads)
                        dsum += static_cast<double>(x[row * {hidden}LL + j]);
                    double dmean = block_sum_n(dsum, double_sum_scratch, lane, warp, kWarps) / {hidden}.0;
                    double dvar = 0.0;
                    for (int j = tid; j < {hidden}; j += kThreads) {{
                        double d = static_cast<double>(x[row * {hidden}LL + j]) - dmean;
                        dvar += d * d;
                    }}
                    dvar = block_sum_n(dvar, double_variance_scratch, lane, warp, kWarps);
                    double dinv = 1.0 / sqrt(dvar / {hidden}.0 + eps);
                    for (int j = tid; j < {hidden}; j += kThreads) {{
                        double scale = static_cast<double>(weight[j]);
                        double offset = {offset_d};
                        y[row * {hidden}LL + j] = out0_type(
                            (static_cast<double>(x[row * {hidden}LL + j]) - dmean) * dinv * scale + offset);
                    }}
                }} else {{
                    bool w_vec2 = (sizeof(in1_type) == 2) && ((((size_t)weight) & 15u) == 0);
                    bool w_vec4 = (sizeof(in1_type) == 4) && ((((size_t)weight) & 15u) == 0);
                    const uint4* w8 = w_vec2 ? reinterpret_cast<const uint4*>(weight) : nullptr;
                    const float4* w4 = w_vec4 ? reinterpret_cast<const float4*>(weight) : nullptr;
                    {bias_vec2_load}
                    if (kVecCache) {{
                        #pragma unroll
                        for (int i = 0; i < kVecPer; ++i) {{
                            int v = tid + i * kThreads;
                            if (v < kVecN) {{
                                uint4 raw = cache[i];
                                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                                float wvals[8];
                                if (w_vec2) {{
                                    uint4 wraw = w8[v];
                                    const in1_type* wp = reinterpret_cast<const in1_type*>(&wraw);
                                    #pragma unroll
                                    for (int k = 0; k < 8; ++k) wvals[k] = static_cast<float>(wp[k]);
                                }} else if (w_vec4) {{
                                    float4 w0 = w4[v * 2], w1 = w4[v * 2 + 1];
                                    wvals[0] = w0.x; wvals[1] = w0.y; wvals[2] = w0.z; wvals[3] = w0.w;
                                    wvals[4] = w1.x; wvals[5] = w1.y; wvals[6] = w1.z; wvals[7] = w1.w;
                                }} else {{
                                    #pragma unroll
                                    for (int k = 0; k < 8; ++k) wvals[k] = static_cast<float>(weight[v * 8 + k]);
                                }}
                                {bias_vec2_val}
                                uint4 outraw;
                                out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {{
                                    float sc = wvals[k];
                                    float of = {bias_vec2_k};
                                    op[k] = out0_type((static_cast<float>(vp[k]) - mean) * inv_std * sc + of);
                                }}
                                y8[v] = outraw;
                            }}
                        }}
                    }} else {{
                        for (int v = tid; v < kVecN; v += kThreads) {{
                            uint4 raw = x8[v];
                            const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                            float wvals[8];
                            if (w_vec2) {{
                                uint4 wraw = w8[v];
                                const in1_type* wp = reinterpret_cast<const in1_type*>(&wraw);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) wvals[k] = static_cast<float>(wp[k]);
                            }} else if (w_vec4) {{
                                float4 w0 = w4[v * 2], w1 = w4[v * 2 + 1];
                                wvals[0] = w0.x; wvals[1] = w0.y; wvals[2] = w0.z; wvals[3] = w0.w;
                                wvals[4] = w1.x; wvals[5] = w1.y; wvals[6] = w1.z; wvals[7] = w1.w;
                            }} else {{
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) wvals[k] = static_cast<float>(weight[v * 8 + k]);
                            }}
                            {bias_vec2_val}
                            uint4 outraw;
                            out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {{
                                float sc = wvals[k];
                                float of = {bias_vec2_k};
                                op[k] = out0_type((static_cast<float>(vp[k]) - mean) * inv_std * sc + of);
                            }}
                            y8[v] = outraw;
                        }}
                    }}
                }}
            }}
        }}
        __global__ __launch_bounds__({vec4_t}) static void kernel_vec4b(
                const in0_type* __restrict__ x, const in1_type* __restrict__ weight{bias_param},
                out0_type* __restrict__ y, double eps) {{
            if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && {vec4_n} > 0) {{
                constexpr int kVecN = {vec4_n};
                constexpr int kThreads = {vec4_t};
                constexpr int kWarps = {vec4_w};
                constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
                constexpr bool kVecCache = kVecPer <= 4;
                long long row = blockIdx.x;
                int tid = threadIdx.x;
                int lane = tid & 31;
                int warp = tid >> 5;
                __shared__ float sum_scratch[kWarps], variance_scratch[kWarps];
                __shared__ double double_sum_scratch[kWarps], double_variance_scratch[kWarps];
                const float4* x4 = reinterpret_cast<const float4*>(x + row * {hidden}LL);
                float4* y4 = reinterpret_cast<float4*>(y + row * {hidden}LL);
                float4 cache[kVecCache ? (kVecPer > 0 ? kVecPer : 1) : 1];
                float sum = 0.0f;
                if (kVecCache) {{
                    #pragma unroll
                    for (int i = 0; i < kVecPer; ++i) {{
                        int v = tid + i * kThreads;
                        if (v < kVecN) {{
                            float4 val = x4[v];
                            cache[i] = val;
                            sum += val.x + val.y + val.z + val.w;
                        }}
                    }}
                }} else {{
                    for (int v = tid; v < kVecN; v += kThreads) {{
                        float4 val = x4[v];
                        sum += val.x + val.y + val.z + val.w;
                    }}
                }}
                sum = block_sum_n(sum, sum_scratch, lane, warp, kWarps);
                float mean = sum / {hidden}.0f;
                float inv_std = 0.0f;
                bool use_double = !isfinite(sum);
                if (!use_double) {{
                    float var = 0.0f;
                    if (kVecCache) {{
                        #pragma unroll
                        for (int i = 0; i < kVecPer; ++i) {{
                            int v = tid + i * kThreads;
                            if (v < kVecN) {{
                                float4 val = cache[i];
                                float dx = val.x - mean, dy = val.y - mean, dz = val.z - mean, dw = val.w - mean;
                                var += dx * dx + dy * dy + dz * dz + dw * dw;
                            }}
                        }}
                    }} else {{
                        for (int v = tid; v < kVecN; v += kThreads) {{
                            float4 val = x4[v];
                            float dx = val.x - mean, dy = val.y - mean, dz = val.z - mean, dw = val.w - mean;
                            var += dx * dx + dy * dy + dz * dz + dw * dw;
                        }}
                    }}
                    var = block_sum_n(var, variance_scratch, lane, warp, kWarps);
                    use_double = !isfinite(var);
                    inv_std = rsqrtf(var / {hidden}.0f + static_cast<float>(eps));
                }}
                if (use_double) {{
                    double dsum = 0.0;
                    for (int j = tid; j < {hidden}; j += kThreads)
                        dsum += static_cast<double>(x[row * {hidden}LL + j]);
                    double dmean = block_sum_n(dsum, double_sum_scratch, lane, warp, kWarps) / {hidden}.0;
                    double dvar = 0.0;
                    for (int j = tid; j < {hidden}; j += kThreads) {{
                        double d = static_cast<double>(x[row * {hidden}LL + j]) - dmean;
                        dvar += d * d;
                    }}
                    dvar = block_sum_n(dvar, double_variance_scratch, lane, warp, kWarps);
                    double dinv = 1.0 / sqrt(dvar / {hidden}.0 + eps);
                    for (int j = tid; j < {hidden}; j += kThreads) {{
                        double scale = static_cast<double>(weight[j]);
                        double offset = {offset_d};
                        y[row * {hidden}LL + j] = out0_type(
                            (static_cast<double>(x[row * {hidden}LL + j]) - dmean) * dinv * scale + offset);
                    }}
                }} else {{
                    bool w_vec = (sizeof(in1_type) == 4) && ((((size_t)weight) & 15u) == 0);
                    const float4* w4 = w_vec ? reinterpret_cast<const float4*>(weight) : nullptr;
                    {bias_vec4_load}
                    if (kVecCache) {{
                        #pragma unroll
                        for (int i = 0; i < kVecPer; ++i) {{
                            int v = tid + i * kThreads;
                            if (v < kVecN) {{
                                float4 val = cache[i];
                                float4 wv = w_vec ? w4[v] : make_float4(
                                    static_cast<float>(weight[v*4]), static_cast<float>(weight[v*4+1]),
                                    static_cast<float>(weight[v*4+2]), static_cast<float>(weight[v*4+3]));
                                {bias_vec4_val}
                                float4 outv;
                                outv.x = (val.x - mean) * inv_std * wv.x + bv.x;
                                outv.y = (val.y - mean) * inv_std * wv.y + bv.y;
                                outv.z = (val.z - mean) * inv_std * wv.z + bv.z;
                                outv.w = (val.w - mean) * inv_std * wv.w + bv.w;
                                y4[v] = outv;
                            }}
                        }}
                    }} else {{
                        for (int v = tid; v < kVecN; v += kThreads) {{
                            float4 val = x4[v];
                            float4 wv = w_vec ? w4[v] : make_float4(
                                static_cast<float>(weight[v*4]), static_cast<float>(weight[v*4+1]),
                                static_cast<float>(weight[v*4+2]), static_cast<float>(weight[v*4+3]));
                            {bias_vec4_val}
                            float4 outv;
                            outv.x = (val.x - mean) * inv_std * wv.x + bv.x;
                            outv.y = (val.y - mean) * inv_std * wv.y + bv.y;
                            outv.z = (val.z - mean) * inv_std * wv.z + bv.z;
                            outv.w = (val.w - mean) * inv_std * wv.w + bv.w;
                            y4[v] = outv;
                        }}
                    }}
                }}
            }}
        }}
        __global__ static void kernel(
                in0_type* x, in1_type* weight{bias_param},
                out0_type* y, double eps) {{
            constexpr int hidden = {hidden};
            long long row = blockIdx.x;
            int tid = threadIdx.x;
            int lane = tid & 31;
            int warp = tid >> 5;
            __shared__ float sum_scratch[4], variance_scratch[4];
            __shared__ double double_sum_scratch[4], double_variance_scratch[4];
            // The row is read once and kept in registers: the mean pass, the
            // variance pass and the write all want the same values, and
            // re-reading them made this kernel move 4x the row where torch's
            // Welford moves 2x -- measured 44.1 us against its 29.7 at
            // b8 s256 d512, which is that ratio. Capped at 8 values per thread
            // so a wide row falls back to re-reading rather than spilling.
            constexpr int kPer = ({hidden} + 127) / 128;
            constexpr bool kCache = kPer <= 8;
            float cache[kCache ? kPer : 1];
            float sum = 0.0f;
            if (kCache) {{
                #pragma unroll
                for (int part = 0; part < kPer; ++part) {{
                    int column = tid + part * 128;
                    if (column < hidden) {{
                        cache[part] = static_cast<float>(x[row * hidden + column]);
                        sum += cache[part];
                    }}
                }}
            }} else {{
                for (int j = tid; j < hidden; j += 128)
                    sum += static_cast<float>(x[row * hidden + j]);
            }}
            sum = block_sum(sum, sum_scratch, lane, warp);
            float mean = sum / hidden;
            float inv_std = 0.0f;
            bool use_double = !isfinite(sum);
            if (!use_double) {{
                float var = 0.0f;
                if (kCache) {{
                    #pragma unroll
                    for (int part = 0; part < kPer; ++part) {{
                        if (tid + part * 128 < hidden) {{
                            float d = cache[part] - mean;
                            var += d * d;
                        }}
                    }}
                }} else {{
                    for (int j = tid; j < hidden; j += 128) {{
                        float d = static_cast<float>(
                            x[row * hidden + j]) - mean;
                        var += d * d;
                    }}
                }}
                var = block_sum(var, variance_scratch, lane, warp);
                use_double = !isfinite(var);
                inv_std = rsqrtf(var / hidden + static_cast<float>(eps));
            }}
            if (use_double) {{
                double double_sum = 0.0;
                for (int j = tid; j < hidden; j += 128)
                    double_sum += static_cast<double>(
                        x[row * hidden + j]);
                double double_mean = block_sum(double_sum, double_sum_scratch, lane, warp) / hidden;
                double double_var = 0.0;
                for (int j = tid; j < hidden; j += 128) {{
                    double d = static_cast<double>(
                        x[row * hidden + j]) - double_mean;
                    double_var += d * d;
                }}
                double_var = block_sum(double_var, double_variance_scratch, lane, warp);
                double double_inv_std = 1.0 / sqrt(double_var / hidden + eps);
                for (int j = tid; j < hidden; j += 128) {{
                    double scale = static_cast<double>(weight[j]);
                    double offset = {offset_d};
                    y[row * hidden + j] = out0_type(
                        (static_cast<double>(x[row * hidden + j])
                         - double_mean)
                        * double_inv_std * scale + offset);
                }}
            }} else {{
                const int parts = kCache ? kPer : (hidden - tid + 127) / 128;
                #pragma unroll
                for (int part = 0; part < parts; ++part) {{
                    int j = tid + part * 128;
                    if (j >= hidden) break;
                    float scale = static_cast<float>(weight[j]);
                    float offset = {offset_f};
                    float xv = kCache ? cache[part]
                                      : static_cast<float>(x[row * hidden + j]);
                    y[row * hidden + j] = out0_type(
                        (xv - mean) * inv_std * scale + offset);
                }}
            }}
        }}
        double eps = data["eps"];
        long long rows = in0->num / {hidden};
        if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && {vec2_n} > 0
                && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {{
            kernel_vec2b<<<(unsigned)rows, {vec2_t}>>>(
                in0_p, in1_p, {bias_arg}out0_p, eps);
        }} else if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && {vec4_n} > 0
                && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {{
            kernel_vec4b<<<(unsigned)rows, {vec4_t}>>>(
                in0_p, in1_p, {bias_arg}out0_p, eps);
        }} else {{
            kernel<<<(unsigned)rows, 128>>>(
                in0_p, in1_p, {bias_arg}out0_p, eps);
        }}
        """


def _nchw_physical(x):
    """Return the dense ``[N, C, H, W]`` source of a ``permute(0, 2, 3, 1)`` view, or None."""
    if not isinstance(x, jt.Var) or len(x.shape) != 4:
        return None
    src = None
    if tuple(x._transpose_view_axes()) == (0, 2, 3, 1):
        src = x._transpose_view_source()
    elif tuple(x._producer_transpose_axes()) == (0, 2, 3, 1):
        src = x._input(0)
    if not isinstance(src, jt.Var) or len(src.shape) != 4 or not src._storage_is_contiguous():
        return None
    if int(src.shape[1]) != int(x.shape[3]):
        return None
    return src


@functools.lru_cache(maxsize=256)
def _nchw_block_rows_source(hidden):
    """Fused NCHW -> NHWC affine LayerNorm using one 128-thread block per spatial row."""
    return f"""
        __device__ __forceinline__ float warp_sum(float value) {{
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            return value;
        }}
        __device__ __forceinline__ double warp_sum_double(double value) {{
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            return value;
        }}
        __global__ static void kernel_nchw_row(
                const in0_type* __restrict__ x,
                const in1_type* __restrict__ weight,
                const in2_type* __restrict__ bias,
                out0_type* __restrict__ y,
                long long spatial, double eps) {{
            long long row = blockIdx.x;
            long long n = row / spatial;
            long long hw = row - n * spatial;
            long long base = n * {hidden}LL * spatial + hw;
            int tid = threadIdx.x;
            int lane = tid & 31;
            int warp = tid >> 5;
            __shared__ float warp_buf[4];
            __shared__ float mean_shared;
            __shared__ float inv_std_shared;
            __shared__ double warp_double_buf[4];
            __shared__ double mean_double_shared;
            __shared__ double inv_std_double_shared;
            __shared__ int use_double;
            constexpr int kPer = ({hidden} + 127) / 128;
            constexpr bool kCache = kPer <= 8;
            float cache[kCache ? kPer : 1];
            float sum = 0.0f;
            if (kCache) {{
                int i = 0;
                for (int j = tid; j < {hidden}; j += blockDim.x, ++i) {{
                    cache[i] = static_cast<float>(x[base + (long long)j * spatial]);
                    sum += cache[i];
                }}
            }} else {{
                for (int j = tid; j < {hidden}; j += blockDim.x)
                    sum += static_cast<float>(x[base + (long long)j * spatial]);
            }}
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {{
                float total = lane < 4 ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0) {{
                    use_double = !isfinite(total);
                    if (!use_double) mean_shared = total / {hidden};
                }}
            }}
            __syncthreads();
            if (!use_double) {{
                float mean = mean_shared;
                float var = 0.0f;
                if (kCache) {{
                    int i = 0;
                    for (int j = tid; j < {hidden}; j += blockDim.x, ++i) {{
                        float d = cache[i] - mean;
                        var += d * d;
                    }}
                }} else {{
                    for (int j = tid; j < {hidden}; j += blockDim.x) {{
                        float d = static_cast<float>(x[base + (long long)j * spatial]) - mean;
                        var += d * d;
                    }}
                }}
                var = warp_sum(var);
                if (lane == 0) warp_buf[warp] = var;
                __syncthreads();
                if (warp == 0) {{
                    float total = lane < 4 ? warp_buf[lane] : 0.0f;
                    total = warp_sum(total);
                    if (lane == 0) {{
                        use_double = !isfinite(total);
                        if (!use_double)
                            inv_std_shared = rsqrtf(total / {hidden} + static_cast<float>(eps));
                    }}
                }}
                __syncthreads();
            }}
            if (use_double) {{
                double double_sum = 0.0;
                for (int j = tid; j < {hidden}; j += blockDim.x)
                    double_sum += static_cast<double>(x[base + (long long)j * spatial]);
                double_sum = warp_sum_double(double_sum);
                if (lane == 0) warp_double_buf[warp] = double_sum;
                __syncthreads();
                if (warp == 0) {{
                    double total = lane < 4 ? warp_double_buf[lane] : 0.0;
                    total = warp_sum_double(total);
                    if (lane == 0) mean_double_shared = total / {hidden};
                }}
                __syncthreads();
                double double_mean = mean_double_shared;
                double double_var = 0.0;
                for (int j = tid; j < {hidden}; j += blockDim.x) {{
                    double d = static_cast<double>(x[base + (long long)j * spatial]) - double_mean;
                    double_var += d * d;
                }}
                double_var = warp_sum_double(double_var);
                if (lane == 0) warp_double_buf[warp] = double_var;
                __syncthreads();
                if (warp == 0) {{
                    double total = lane < 4 ? warp_double_buf[lane] : 0.0;
                    total = warp_sum_double(total);
                    if (lane == 0) inv_std_double_shared = 1.0 / sqrt(total / {hidden} + eps);
                }}
                __syncthreads();
                double double_inv_std = inv_std_double_shared;
                for (int j = tid; j < {hidden}; j += blockDim.x) {{
                    double scale = static_cast<double>(weight[j]);
                    double offset = static_cast<double>(bias[j]);
                    y[row * {hidden} + j] = out0_type(
                        (static_cast<double>(x[base + (long long)j * spatial]) - double_mean)
                        * double_inv_std * scale + offset);
                }}
            }} else {{
                float mean = mean_shared;
                float inv_std = inv_std_shared;
                int i = 0;
                for (int j = tid; j < {hidden}; j += blockDim.x, ++i) {{
                    float scale = static_cast<float>(weight[j]);
                    float offset = static_cast<float>(bias[j]);
                    float xv = kCache ? cache[i] : static_cast<float>(x[base + (long long)j * spatial]);
                    y[row * {hidden} + j] = out0_type((xv - mean) * inv_std * scale + offset);
                }}
            }}
        }}
        double eps = data["eps"];
        long long spatial = (long long)in0->shape[2] * in0->shape[3];
        long long rows = (long long)in0->shape[0] * spatial;
        if (rows > 0)
            kernel_nchw_row<<<(unsigned)rows, 128>>>(in0_p, in1_p, in2_p, out0_p, spatial, eps);
    """


def _unwrap_fp32_cast(value):
    if (isinstance(value, jt.Var) and not value.is_finished
            and value._producer_unary() == "float32"):
        ins = value._inputs()
        if len(ins) == 1 and _jittor_dtype_name(ins[0].dtype) in ("float16", "bfloat16"):
            return ins[0]
    return value


def _try_fused_residual_affine_ln(x, hidden, weight, bias, eps_value, ignore_consumer):
    if (x.is_finished or x.ndim not in (2, 3) or not x._storage_is_contiguous()
            or not weight._storage_is_contiguous() or not bias._storage_is_contiguous()
            or weight.ndim != 1 or bias.ndim != 1):
        return None
    x_dtype = _jittor_dtype_name(x.dtype)
    if x_dtype not in ("bfloat16", "float16"):
        return None
    if (_jittor_dtype_name(weight.dtype) not in ("bfloat16", "float16", "float32")
            or _jittor_dtype_name(bias.dtype) not in ("bfloat16", "float16", "float32")):
        return None
    if dispatch_context(x, weight, bias).backend != "cuda":
        return None
    x_shape = tuple(int(s) for s in x.shape)
    total_rows = int(x.numel()) // hidden
    if total_rows <= 0:
        return None
    from jittor.backends.cuda.kernels.nn.modulated_layer_norm_cuda import (
        _PACK_HEADER,
        _match_modulated_ln_residual,
        _modulated_ln_source,
    )
    res_match = _match_modulated_ln_residual(x, x_shape, x_dtype, total_rows, True, ignore_consumer)
    if res_match is None:
        return None
    res_mode, base_a, res_inputs, res_data, g1_mode, g2_mode, gate_add = res_match
    many_rows = total_rows >= 512
    y, res_out = _stop_grad_outputs(jt.code(
        [x.shape, x.shape],
        [x_dtype, x_dtype],
        [base_a, weight, bias, *res_inputs],
        cuda_header=_PACK_HEADER,
        cuda_src=_modulated_ln_source(
            hidden, False, 0, many_rows, False, True,
            res_mode=res_mode, gate1_mode=g1_mode, gate2_mode=g2_mode,
            gate_additive=gate_add,
        ),
        data={
            "eps": eps_value,
            "rows_per_mod": float(total_rows),
            "scale_pitch": float(hidden),
            "shift_pitch": float(hidden),
            "scale_offset": 0.0,
            "shift_offset": 0.0,
            **res_data,
        },
    ))
    if jt.core._replace_pending_var(x, res_out, ignore_consumer):
        from jittor._runtime.step_capture import _remember_pure_code
        _remember_pure_code(x)
        return _remember_pure_code(y)
    return None


def _offer_narrow_layer_norm(y, x, normalized_shape, weight, bias, eps):
    if not jt.flags.no_grad or jt.flags.amp_reg:
        return y
    narrow = None
    widen = getattr(x, "_jt_widen_src", None)
    if (widen is not None and isinstance(widen[0], jt.Var)
            and (widen[0].var_ptr, widen[0]._saved_storage_version()) == widen[1]
            and _jittor_dtype_name(widen[0].dtype) in ("float16", "bfloat16")
            and tuple(widen[0].shape) == tuple(x.shape)):
        narrow = widen[0]
    elif x._producer_unary() == "float32":
        inputs = x._inputs()
        if len(inputs) == 1 and _jittor_dtype_name(inputs[0].dtype) in ("float16", "bfloat16"):
            narrow = inputs[0]
    if narrow is None:
        return y
    w_src = _unwrap_fp32_cast(weight)
    b_src = _unwrap_fp32_cast(bias)
    operands = tuple(value for value in (narrow, w_src, b_src) if isinstance(value, jt.Var))
    versions = tuple(value._saved_storage_version() for value in operands)

    def rebuild(dtype):
        if (dtype != _jittor_dtype_name(narrow.dtype) or not jt.flags.no_grad or jt.flags.amp_reg
                or tuple(value._saved_storage_version() for value in operands) != versions):
            return None
        return _layer_norm_no_grad_cuda(
            narrow, normalized_shape, w_src, b_src, eps, ignore_consumer=x)

    y._jt_narrow_layer_norm = (y._saved_storage_version(), rebuild)
    return y


@optional_kernel("nn.layer_norm.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("float16", "bfloat16", "float32"),
                 supports=_supports_layer_norm_inference)
def _layer_norm_no_grad_cuda(
        x, normalized_shape, weight, bias, eps, *, allow_bfloat16=True, ignore_consumer=None):
    hidden = int(normalized_shape[0])
    w_is_var = isinstance(weight, jt.Var)
    b_is_var = isinstance(bias, jt.Var)
    scalar_affine = not w_is_var and not b_is_var
    eps_value = float(eps)
    # Fuse pending residual / mixed-FP32 gated residual into narrow affine LayerNorm
    # (e.g. Transformer norm2 right after a gated attention residual).
    if (w_is_var and b_is_var and jt.code is _ORIGINAL_JT_CODE
            and not getattr(jt, "has_rocm", False) and not getattr(jt, "has_acl", False)
            and jt.has_cuda and not getattr(jt.flags, "amp_reg", 0)):
        fused = _try_fused_residual_affine_ln(x, hidden, weight, bias, eps_value, ignore_consumer)
        if fused is not None:
            return fused
    # Precompiled zero-JIT CUDA LayerNorm (supports float32/float16/bfloat16,
    # affine, weight-only `bias=None/0`, and unit non-affine). Skip if a caller
    # monkeypatched `jt.code` to inspect fallback kernel sources.
    if (jt.code is _ORIGINAL_JT_CODE
            and not getattr(jt, "has_rocm", False) and not getattr(jt, "has_acl", False)
            and jt.has_cuda and not getattr(jt.flags, "amp_reg", 0)):
        xd = _jittor_dtype_name(x.dtype)
        w_ok = (w_is_var and _jittor_dtype_name(weight.dtype) == xd and weight.ndim == 1) or _is_one_weight(weight)
        b_ok = (b_is_var and _jittor_dtype_name(bias.dtype) == xd and bias.ndim == 1) or _is_zero_bias(bias)
        if xd in ("float32", "float16", "bfloat16") and w_ok and b_ok:
            w_arg = weight if w_is_var else None
            b_arg = bias if b_is_var else None
            plain_non_affine = scalar_affine and w_arg is None and b_arg is None
            narrow_candidate = (
                not scalar_affine and jt.flags.no_grad and not jt.flags.amp_reg
                and not x.is_finished and x._producer_unary() == "float32"
            )
            # Do not eagerly execute plain non-affine LayerNorm (may fuse into
            # modulated LayerNorm) or FP32-cast affine LayerNorm (may narrow via
            # `.type_as(...)` and fuse its pending residual).
            if _CUDA_EAGER_LN is not None and not plain_non_affine and not narrow_candidate:
                eager = _CUDA_EAGER_LN(x, w_arg, b_arg, eps_value)
                if eager is not None:
                    return eager
            if w_arg is not None or b_arg is None:
                # When an FP32 LayerNorm consumes a pending cast from BF16/FP16
                # in lazy inference (e.g. FP32LayerNorm returning from an
                # nn.Module into `* (1 + scale) + shift` or `.type_as(x)`), a
                # module-boundary auto_flush would otherwise materialize this
                # LayerNorm and its upstream residual right before downstream
                # fusion replaces the whole chain. Wrapping with a bit-exact
                # elementwise identity (`* 1.0f`) defers auto_flush past the
                # module boundary (executor skips OpType::element roots); once
                # modulation or narrowing replaces it, both ops are dropped
                # with zero GPU work.
                defer_flush = (
                    xd == "float32" and jt.flags.no_grad and not jt.flags.amp_reg
                    and not jt.flags.keep_graph
                    and (jt.flags.async_flush_ops > 0 or jt.flags.auto_flush_ops > 0)
                    and not x.is_finished and x._producer_unary() == "float32"
                )
                if w_arg is not None and b_arg is not None:
                    y = _BACKEND_LAYER_NORM(x, w_arg, b_arg, eps_value)
                    if y is not None:
                        if defer_flush:
                            y = jt.core.ops.multiply(y, jt.float32(1.0).stop_grad())
                        return _offer_narrow_layer_norm(y, x, normalized_shape, weight, bias, eps)
                elif w_arg is not None:
                    y = _BACKEND_LAYER_NORM(x, w_arg, eps_value)
                    if y is not None:
                        if defer_flush:
                            y = jt.core.ops.multiply(y, jt.float32(1.0).stop_grad())
                        return _offer_narrow_layer_norm(y, x, normalized_shape, weight, bias, eps)
                else:
                    y = _BACKEND_LAYER_NORM(x, eps_value)
                    if y is not None:
                        if defer_flush:
                            y = jt.core.ops.multiply(y, jt.float32(1.0).stop_grad())
                            y = _offer_narrow_layer_norm(y, x, normalized_shape, weight, bias, eps)
                        y._jt_plain_ln = (x, eps_value)
                        return y
    if scalar_affine:
        scale_value = float(weight)
        offset_value = float(bias)
        scale_literal = f"{scale_value:.9e}f"
        offset_literal = f"{offset_value:.9e}f"
        if _warp_rows(x, hidden):
            affine = ("", f"* {scale_literal} + {offset_literal}",
                      f"* {scale_value!r} + {offset_value!r}")
            y = jt.code(
                x.shape, x.dtype, [x],
                cuda_src=_warp_rows_source(hidden, affine)
                + _warp_rows_launch(hidden, "in0_p, out0_p"),
                data={"eps": eps_value})
            if scale_value == 1.0 and offset_value == 0.0:
                y._jt_plain_ln = (x, eps_value)
            return y
        y = jt.code(
            x.shape,
            x.dtype,
            [x],
            cuda_src=_block_rows_source_scalar(hidden, offset_literal, scale_literal),
            data={"eps": eps_value},
        )
        if scale_value == 1.0 and offset_value == 0.0:
            y._jt_plain_ln = (x, eps_value)
        return y
    if w_is_var and not b_is_var:
        y = jt.code(x.shape, x.dtype, [x, weight],
                    cuda_src=_weight_only_source(hidden, _warp_rows(x, hidden), float(bias or 0.0)),
                    data={"eps": eps_value})
        return _offer_narrow_layer_norm(
            _stop_grad_outputs(y), x, normalized_shape, weight, bias, eps)
    if not b_is_var:
        return None
    nchw_src = _nchw_physical(x)
    if nchw_src is not None:
        spatial = int(nchw_src.shape[2]) * int(nchw_src.shape[3])
        # On large FP32 feature maps the block-row kernel gathers each
        # channel from a different memory segment. A tiled contiguous copy
        # and the vectorized dense kernel make coalesced accesses in both
        # passes and consume less device time.
        prefer_dense = (
            spatial >= 32 and x.numel() >= (1 << 20)
            and _jittor_dtype_name(x.dtype) == "float32"
            and dispatch_context(x).backend == "cuda"
        )
        if spatial > 0 and not prefer_dense:
            y = jt.code(x.shape, x.dtype, [nchw_src, weight, bias],
                        cuda_src=_nchw_block_rows_source(hidden), data={"eps": eps_value})
            return _offer_narrow_layer_norm(
                _stop_grad_outputs(y), x, normalized_shape, weight, bias, eps)
    y = jt.code(x.shape, x.dtype, [x, weight, bias],
                cuda_src=_affine_source(hidden, _warp_rows(x, hidden)),
                data={"eps": eps_value})
    return _offer_narrow_layer_norm(
        _stop_grad_outputs(y), x, normalized_shape, weight, bias, eps)


def _weight_only_source(hidden, warp, offset_value=0.0):
    offset_literal = f"{offset_value:.9e}f"
    if warp:
        affine = ("in1_type* weight, ",
                  f"* static_cast<float>(weight[j]) + {offset_literal}",
                  f"* static_cast<double>(weight[j]) + {offset_value!r}")
        return (_warp_rows_source(hidden, affine)
                + _warp_rows_launch(hidden, "in0_p, in1_p, out0_p"))
    return _block_rows_source(hidden, has_bias=False,
                              offset_literal=offset_literal, offset_value=offset_value)


@functools.lru_cache(maxsize=128)
def _residual_layer_norm_source(hidden, clipped, narrow, has_bias=True, const_bounds=False, has_rscale=False):
    pack = 8 if narrow else 4
    vectors, threads, _ = _ln_vec_threads(hidden, pack)
    next_index = 4 if has_bias else 3
    if has_rscale:
        rscale_index = next_index
        next_index += 1
        rscale_parameter = f", const in{rscale_index}_type* rscale"
        rscale_argument = f", in{rscale_index}_p"
        rscale_load = """
            const uint4 rsc = residual_ln_load(rscale, v,
                (reinterpret_cast<uintptr_t>(rscale) & 15) == 0);
            const auto* rsv = reinterpret_cast<const in0_type*>(&rsc);
        """
        residual_add_expr = "float value = float(in0_type(float(av[k]) + float(in0_type(float(bv[k]) * float(rsv[k])))));"
    else:
        rscale_parameter = ""
        rscale_argument = ""
        rscale_load = ""
        residual_add_expr = "float value = float(in0_type(float(av[k]) + float(bv[k])));"
    lower_index = next_index
    upper_index = lower_index + 1
    if clipped and const_bounds:
        clipping = ""
        bound_parameters = ", float lower, float upper"
        bounds = ', float(data["lower"]), float(data["upper"])'
    elif clipped:
        clipping = (
            f"const float lower = float(in{lower_index}_p[0]), upper = float(in{upper_index}_p[0]);"
        )
        bound_parameters = (
            f", const in{lower_index}_type* in{lower_index}_p, const in{upper_index}_type* in{upper_index}_p"
        )
        bounds = f", in{lower_index}_p, in{upper_index}_p"
    else:
        clipping = ""
        bound_parameters = ""
        bounds = ""
    clamp_value = """
                value = isnan(lower) || value < lower ? lower : value;
                value = isnan(upper) || value > upper ? upper : value;
    """ if clipped else ""
    bias_parameter = ", const in3_type* bias" if has_bias else ""
    bias_argument = ", in3_p" if has_bias else ""
    vector_bias = """
                const uint4 offset = residual_ln_load(bias, v,
                    (reinterpret_cast<uintptr_t>(bias) & 15) == 0);
                const auto* b = reinterpret_cast<const in3_type*>(&offset);
    """ if has_bias else ""
    offset_f = "float(b[k])" if has_bias else "0.0f"
    offset_d = "double(bias[j])" if has_bias else "0.0"
    accumulation = "sum += value;" if narrow else ""
    vector_sum = "" if narrow else "sum += cached[i][0] + cached[i][1] + cached[i][2] + cached[i][3];"
    header = f"""
    namespace jittor {{
    template<class T>
    __device__ __forceinline__ uint4 residual_ln_load(
            const T* data, int64_t vector, bool aligned) {{
        if (aligned) return reinterpret_cast<const uint4*>(data)[vector];
        uint4 packed;
        auto* values = reinterpret_cast<T*>(&packed);
        #pragma unroll
        for (int k = 0; k < {pack}; ++k)
            values[k] = data[vector * {pack} + k];
        return packed;
    }}

    template<int warps, class Acc>
    __device__ __forceinline__ Acc residual_ln_sum(Acc value, Acc* scratch) {{
        for (int stride = 16; stride > 0; stride >>= 1)
            value += __shfl_down_sync(0xffffffff, value, stride);
        const int lane = threadIdx.x & 31;
        if (warps == 1)
            return __shfl_sync(0xffffffff, value, 0);
        if (lane == 0) scratch[threadIdx.x >> 5] = value;
        __syncthreads();
        value = lane < warps ? scratch[lane] : Acc(0);
        for (int stride = 16; stride > 0; stride >>= 1)
            value += __shfl_down_sync(0xffffffff, value, stride);
        return __shfl_sync(0xffffffff, value, 0);
    }}

    template<int threads>
    __global__ __launch_bounds__(threads) static void residual_layer_norm(
            const in0_type* left, const in1_type* right, const in2_type* weight{bias_parameter}{rscale_parameter},
            out0_type* output, out1_type* residual,
            double eps{bound_parameters}) {{
        constexpr int vecs = {vectors}, pack = {pack}, warps = threads / 32;
        constexpr int per_thread = (vecs + threads - 1) / threads;
        const int64_t first = int64_t(blockIdx.x) * {hidden};
        uint4* residual_vec = reinterpret_cast<uint4*>(residual + first);
        uint4* output_vec = reinterpret_cast<uint4*>(output + first);
        __shared__ float sums[warps], variances[warps];
        __shared__ double wide_sums[warps], wide_variances[warps];
        float cached[per_thread][pack];
        float sum = 0.0f;
        {clipping}
        #pragma unroll
        for (int i = 0; i < per_thread; ++i) {{
            const int v = threadIdx.x + i * threads;
            if (v >= vecs) break;
            const uint4 a = residual_ln_load(left + first, v,
                (reinterpret_cast<uintptr_t>(left) & 15) == 0);
            const uint4 b = residual_ln_load(right + first, v,
                (reinterpret_cast<uintptr_t>(right) & 15) == 0);
            const auto* av = reinterpret_cast<const in0_type*>(&a);
            const auto* bv = reinterpret_cast<const in1_type*>(&b);
            {rscale_load}
            uint4 result;
            auto* values = reinterpret_cast<out1_type*>(&result);
            #pragma unroll
            for (int k = 0; k < pack; ++k) {{
                {residual_add_expr}
                {clamp_value}
                values[k] = out1_type(value);
                cached[i][k] = value;
                {accumulation}
            }}
            {vector_sum}
            residual_vec[v] = result;
        }}
        const float mean = residual_ln_sum<warps>(sum, sums) / {hidden}.0f;
        float variance = 0.0f;
        #pragma unroll
        for (int i = 0; i < per_thread; ++i) {{
            if (threadIdx.x + i * threads >= vecs) break;
            #pragma unroll
            for (int k = 0; k < pack; ++k) {{
                const float centered = cached[i][k] - mean;
                variance += centered * centered;
            }}
        }}
        variance = residual_ln_sum<warps>(variance, variances);
        if (isfinite(variance)) {{
            const float inv_std = rsqrtf(variance / {hidden}.0f + float(eps));
            #pragma unroll
            for (int i = 0; i < per_thread; ++i) {{
                const int v = threadIdx.x + i * threads;
                if (v >= vecs) break;
                uint4 result;
                auto* values = reinterpret_cast<out0_type*>(&result);
                const uint4 scale = residual_ln_load(weight, v,
                    (reinterpret_cast<uintptr_t>(weight) & 15) == 0);
                const auto* w = reinterpret_cast<const in2_type*>(&scale);
                {vector_bias}
                #pragma unroll
                for (int k = 0; k < pack; ++k) {{
                    values[k] = out0_type((cached[i][k] - mean) * inv_std * float(w[k]) + {offset_f});
                }}
                output_vec[v] = result;
            }}
        }} else {{
            __syncthreads();
            double double_sum = 0.0;
            for (int j = threadIdx.x; j < {hidden}; j += threads)
                double_sum += double(residual[first + j]);
            const double double_mean = residual_ln_sum<warps>(double_sum, wide_sums) / {hidden}.0;
            double double_var = 0.0;
            for (int j = threadIdx.x; j < {hidden}; j += threads) {{
                const double centered = double(residual[first + j]) - double_mean;
                double_var += centered * centered;
            }}
            double_var = residual_ln_sum<warps>(double_var, wide_variances);
            const double inv_std = 1.0 / sqrt(double_var / {hidden}.0 + eps);
            for (int j = threadIdx.x; j < {hidden}; j += threads) {{
                const double centered = double(residual[first + j]) - double_mean;
                output[first + j] = out0_type(centered * inv_std * double(weight[j]) + {offset_d});
            }}
        }}
    }}
    """ + (f"""
    __global__ __launch_bounds__(256) static void residual_layer_norm_warp(
            const in0_type* left, const in1_type* right, const in2_type* weight{bias_parameter}{rscale_parameter},
            out0_type* output, out1_type* residual,
            long long rows, double eps{bound_parameters}) {{
        constexpr int vecs = {vectors}, pack = {pack};
        constexpr int per_lane = (vecs + 31) / 32;
        const long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int lane = threadIdx.x & 31;
        if (row >= rows) return;
        const int64_t first = int64_t(row) * {hidden};
        uint4* residual_vec = reinterpret_cast<uint4*>(residual + first);
        uint4* output_vec = reinterpret_cast<uint4*>(output + first);
        float cached[per_lane][pack];
        float sum = 0.0f;
        {clipping}
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {{
            const int v = lane + i * 32;
            if (v >= vecs) break;
            const uint4 a = residual_ln_load(left + first, v,
                (reinterpret_cast<uintptr_t>(left) & 15) == 0);
            const uint4 b = residual_ln_load(right + first, v,
                (reinterpret_cast<uintptr_t>(right) & 15) == 0);
            const auto* av = reinterpret_cast<const in0_type*>(&a);
            const auto* bv = reinterpret_cast<const in1_type*>(&b);
            {rscale_load}
            uint4 result;
            auto* values = reinterpret_cast<out1_type*>(&result);
            #pragma unroll
            for (int k = 0; k < pack; ++k) {{
                {residual_add_expr}
                {clamp_value}
                values[k] = out1_type(value);
                cached[i][k] = value;
                {accumulation}
            }}
            {vector_sum}
            residual_vec[v] = result;
        }}
        for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
        const float mean = sum / {hidden}.0f;
        float variance = 0.0f;
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {{
            if (lane + i * 32 >= vecs) break;
            #pragma unroll
            for (int k = 0; k < pack; ++k) {{
                const float centered = cached[i][k] - mean;
                variance += centered * centered;
            }}
        }}
        for (int s = 16; s > 0; s >>= 1) variance += __shfl_xor_sync(0xffffffffu, variance, s);
        if (isfinite(variance)) {{
            const float inv_std = rsqrtf(variance / {hidden}.0f + float(eps));
            #pragma unroll
            for (int i = 0; i < per_lane; ++i) {{
                const int v = lane + i * 32;
                if (v >= vecs) break;
                uint4 result;
                auto* values = reinterpret_cast<out0_type*>(&result);
                const uint4 scale = residual_ln_load(weight, v,
                    (reinterpret_cast<uintptr_t>(weight) & 15) == 0);
                const auto* w = reinterpret_cast<const in2_type*>(&scale);
                {vector_bias}
                #pragma unroll
                for (int k = 0; k < pack; ++k) {{
                    values[k] = out0_type((cached[i][k] - mean) * inv_std * float(w[k]) + {offset_f});
                }}
                output_vec[v] = result;
            }}
        }} else {{
            double double_sum = 0.0;
            for (int j = lane; j < {hidden}; j += 32)
                double_sum += double(residual[first + j]);
            for (int s = 16; s > 0; s >>= 1) double_sum += __shfl_xor_sync(0xffffffffu, double_sum, s);
            const double double_mean = double_sum / {hidden}.0;
            double double_var = 0.0;
            for (int j = lane; j < {hidden}; j += 32) {{
                const double centered = double(residual[first + j]) - double_mean;
                double_var += centered * centered;
            }}
            for (int s = 16; s > 0; s >>= 1) double_var += __shfl_xor_sync(0xffffffffu, double_var, s);
            const double inv_std = 1.0 / sqrt(double_var / {hidden}.0 + eps);
            for (int j = lane; j < {hidden}; j += 32) {{
                const double centered = double(residual[first + j]) - double_mean;
                output[first + j] = out0_type(centered * inv_std * double(weight[j]) + {offset_d});
            }}
        }}
    }}
    """ if hidden <= 1024 else "") + """
    } // namespace jittor
    """
    arguments = f'in0_p, in1_p, in2_p{bias_argument}{rscale_argument}, out0_p, out1_p, data["eps"]{bounds}'
    warp_arguments = f'in0_p, in1_p, in2_p{bias_argument}{rscale_argument}, out0_p, out1_p, (long long)rows, data["eps"]{bounds}'
    source = f"const auto rows = in0->num / {hidden};\n"
    if hidden <= 1024:
        source += f"""
        if (rows >= 1024)
            residual_layer_norm_warp<<<(rows + 7) / 8, 256>>>({warp_arguments});
        else
        """
    exact_threads = vectors if (128 < vectors <= 256 and (vectors % 32) == 0) else 0
    if exact_threads:
        # Exact 1-vector-per-thread block when `vectors` is a warp multiple (e.g.
        # H=1280 FP16/BF16 -> 160 threads = 5 warps, H=768 FP32 -> 192 threads = 6 warps):
        # 100% uniform thread work with zero idle lanes or 2nd-vector imbalance.
        source += f"""
        residual_layer_norm<{exact_threads}><<<rows, {exact_threads}>>>({arguments});
        CHECK(cudaGetLastError() == cudaSuccess);
    """
    else:
        if hidden > 1024 and narrow and 128 < vectors <= 256:
            source += f"""
        if (rows >= 1024)
            residual_layer_norm<128><<<rows, 128>>>({arguments});
        else
        """
        source += f"""
        residual_layer_norm<{threads}><<<rows, {threads}>>>({arguments});
        CHECK(cudaGetLastError() == cudaSuccess);
    """
    return header, source


@functools.lru_cache(maxsize=256)
def _affine_source_cached(hidden, warp):
    if warp:
        affine = ("in1_type* weight, in2_type* bias, ",
                  "* static_cast<float>(weight[j]) + static_cast<float>(bias[j])",
                  "* static_cast<double>(weight[j]) + static_cast<double>(bias[j])")
        return (_warp_rows_source(hidden, affine)
                + _warp_rows_launch(hidden, "in0_p, in1_p, in2_p, out0_p"))
    return _block_rows_source(hidden)


def _affine_source(hidden, warp, _legacy_warp=None):
    """The kernel for a Var weight and bias: a warp a row, or a block.

    Also what the native module call builds a `LayerNorm`'s inference
    operator from (`src/bindings/pyjt/py_module_call.cc`).
    """
    if _legacy_warp is not None:
        warp = _legacy_warp
    return _affine_source_cached(int(hidden), bool(warp))


def _modulated_layer_norm_pure_supports(x, scale, shift, eps, one_plus=True, ignore_consumer=None):
    from jittor.backends.cuda.kernels.nn.modulated_layer_norm_cuda import (
        _supports_modulated_layer_norm,
    )
    return _supports_modulated_layer_norm(x, scale, shift, eps, one_plus, ignore_consumer)


@optional_kernel("nn.layer_norm.modulated", "cuda",
                 dtypes=("bfloat16", "float16", "float32"),
                 supports=_modulated_layer_norm_pure_supports, priority=1)
def _modulated_layer_norm_pure_cuda(x, scale, shift, eps, one_plus=True, ignore_consumer=None):
    """Preserve StepCapture constant-folding purity matching FastLayerNormOp."""
    from jittor.backends.cuda.kernels.nn.modulated_layer_norm_cuda import (
        _modulated_layer_norm_no_grad_cuda,
    )
    before_ptr = x.var_ptr if isinstance(x, jt.Var) else None
    impl = getattr(_modulated_layer_norm_no_grad_cuda, "__wrapped__", _modulated_layer_norm_no_grad_cuda)
    out = impl(x, scale, shift, eps, one_plus, ignore_consumer=ignore_consumer)
    if out is not None:
        from jittor._runtime.step_capture import _remember_pure_code
        out = _remember_pure_code(out)
        if before_ptr is not None and x.var_ptr != before_ptr:
            _remember_pure_code(x)
    return out


@optional_kernel("nn.layer_norm.modulated.mixed", "cuda", priority=1)
def _mixed_modulated_layer_norm_pure_cuda(x, scale, shift, eps, one_plus=True, *,
                                          output_dtype, ignore_consumer=None):
    from jittor.backends.cuda.kernels.nn.modulated_layer_norm_cuda import (
        _mixed_modulated_layer_norm,
    )
    before_ptr = x.var_ptr if isinstance(x, jt.Var) else None
    impl = getattr(_mixed_modulated_layer_norm, "__wrapped__", _mixed_modulated_layer_norm)
    out = impl(x, scale, shift, eps, one_plus, output_dtype=output_dtype,
               ignore_consumer=ignore_consumer)
    if out is not None:
        from jittor._runtime.step_capture import _remember_pure_code
        out = _remember_pure_code(out)
        if before_ptr is not None and x.var_ptr != before_ptr:
            _remember_pure_code(x)
    return out
