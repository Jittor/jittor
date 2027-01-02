"""CUDA depthwise convolution forward and gradient kernels."""

import jittor as jt
from jittor._core.dtypes import dtype_name


def depthwise_forward_nhwc(x_nhwc, weight, output_shape_nhwc, stride, padding, dilation,
                           *, affine=None, silu=False):
    """Channels-last (NHWC) depthwise conv2d kernel avoiding NCHW<->NHWC copies."""
    Kh, Kw = int(weight.shape[-2]), int(weight.shape[-1])
    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])
    inputs = [x_nhwc, weight]
    if affine is not None:
        inputs.extend(affine)
    scale, shift = ("in2_p", "in3_p") if affine is not None else ("nullptr", "nullptr")
    return jt.code(
        output_shape_nhwc,
        x_nhwc.dtype,
        inputs,
        cuda_header="""
        template <typename T, int KH, int KW, int SH, int SW, int DH, int DW,
                  bool AFFINE, bool SILU>
        __global__ void KernelDepthwiseConvNHWC(
            const T* __restrict__ input_data,
            const T* __restrict__ filter_data,
            const T* __restrict__ scale,
            const T* __restrict__ shift,
            int N, int H, int W, int C,
            int OH, int OW, int PH, int PW,
            T* __restrict__ output_data) {
            int total = N * OH * OW * C;
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= total) return;
            int c = idx % C;
            int tmp = idx / C;
            int ow = tmp % OW;
            tmp /= OW;
            int oh = tmp % OH;
            int n = tmp / OH;
            int h_in_start = oh * SH - PH;
            int w_in_start = ow * SW - PW;
            const T* w_ptr = filter_data + c * (KH * KW);
            const T* x_batch = input_data + ((size_t)n * H * W) * C + c;
            float acc = 0.0f;
            #pragma unroll
            for (int kh = 0; kh < KH; ++kh) {
                int h_in = h_in_start + kh * DH;
                if ((unsigned)h_in < (unsigned)H) {
                    const T* x_row = x_batch + ((size_t)h_in * W) * C;
                    #pragma unroll
                    for (int kw = 0; kw < KW; ++kw) {
                        int w_in = w_in_start + kw * DW;
                        if ((unsigned)w_in < (unsigned)W) {
                            acc = fmaf(
                                static_cast<float>(w_ptr[kh * KW + kw]),
                                static_cast<float>(x_row[(size_t)w_in * C]),
                                acc);
                        }
                    }
                }
            }
            T result = static_cast<T>(acc);
            if (AFFINE) {
                // Retain the convolution, multiply and add dtype boundaries.
                T scaled = static_cast<T>(static_cast<float>(result) * static_cast<float>(scale[c]));
                result = static_cast<T>(static_cast<float>(scaled) + static_cast<float>(shift[c]));
            }
            if (SILU) {
                float value = static_cast<float>(result);
                result = static_cast<T>(value * (1.0f / (1.0f + expf(-value))));
            }
            output_data[idx] = result;
        }
        """,
        cuda_src=f"""
            const int N = in0_shape0;
            const int H = in0_shape1;
            const int W = in0_shape2;
            const int C = in0_shape3;
            const int OH = out0_shape1;
            const int OW = out0_shape2;
            const int total = N * OH * OW * C;
            if (total > 0) {{
                const int threads = 256;
                const int blocks = (total + threads - 1) / threads;
                KernelDepthwiseConvNHWC<in0_type, {Kh}, {Kw}, {sh}, {sw}, {dh}, {dw},
                                         {str(affine is not None).lower()}, {str(silu).lower()}>
                    <<<blocks, threads>>>(
                        in0_p, in1_p, {scale}, {shift}, N, H, W, C, OH, OW, {ph}, {pw}, out0_p);
            }}
        """,
    )


_DEPTHWISE_ROWS_KERNEL = r"""
template <typename T, int KH, int KW, int ROWS, bool BIAS, bool SEED_BIAS>
__global__ void depthwise_reuse_rows(
        const T* __restrict__ x, const T* __restrict__ weight,
        const T* __restrict__ bias, T* __restrict__ out,
        int channels, int height, int width,
        int oh, int ow, int ph, int pw) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    const int column_tiles = (ow + 1) / 2;
    const int row = (item / column_tiles) * ROWS;
    if (row >= oh) return;
    const int column = (item % column_tiles) * 2;
    const int channel = blockIdx.y;
    const size_t plane = (size_t)blockIdx.z * channels + channel;
    x += plane * height * width;
    out += plane * oh * ow;
    weight += channel * KH * KW;
    float filter[KH * KW];
    #pragma unroll
    for (int i = 0; i < KH * KW; ++i) filter[i] = static_cast<float>(weight[i]);

    const float shift = BIAS ? static_cast<float>(bias[channel]) : 0.f;
    float result[ROWS][2] = {};
    if (SEED_BIAS) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) result[r][0] = result[r][1] = shift;
    }
    #pragma unroll
    for (int i = 0; i < KH + ROWS - 1; ++i) {
        const int h = row - ph + i;
        if ((unsigned)h >= (unsigned)height) continue;
        #pragma unroll
        for (int j = 0; j <= KW; ++j) {
            const int w = column - pw + j;
            if ((unsigned)w >= (unsigned)width) continue;
            const float pixel = static_cast<float>(x[h * width + w]);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (i >= r && i < r + KH) {
                    if (j < KW)
                        result[r][0] = fmaf(filter[(i - r) * KW + j], pixel, result[r][0]);
                    if (j > 0)
                        result[r][1] = fmaf(filter[(i - r) * KW + j - 1], pixel, result[r][1]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (row + r < oh) {
            T* pair = out + (row + r) * ow + column;
            pair[0] = static_cast<T>(BIAS && !SEED_BIAS ? result[r][0] + shift : result[r][0]);
            if (column + 1 < ow)
                pair[1] = static_cast<T>(BIAS && !SEED_BIAS ? result[r][1] + shift : result[r][1]);
        }
    }
}
"""


def _depthwise_forward_rows(x, weight, output_shape, padding, bias=None):
    batch, channels, height, width = x.shape
    kh, kw = weight.shape[-2:]
    oh, ow = output_shape[-2:]
    rows = 4 if oh >= 8 else 2
    items = ((oh + rows - 1) // rows) * ((ow + 1) // 2)
    threads = 32 if items <= 64 else 128
    blocks = (items + threads - 1) // threads
    inputs = [x, weight] if bias is None else [x, weight, bias]
    bias_pointer = "nullptr" if bias is None else "in2_p"
    seed_bias = bias is not None and dtype_name(x.dtype) == "bfloat16"
    return jt.code(output_shape, x.dtype, inputs, cuda_header=_DEPTHWISE_ROWS_KERNEL, cuda_src=f"""
        depthwise_reuse_rows<in0_type, {kh}, {kw}, {rows},
                             {str(bias is not None).lower()}, {str(seed_bias).lower()}>
            <<<dim3({blocks}, {channels}, {batch}), {threads}>>>(
                in0_p, in1_p, {bias_pointer}, out0_p, {channels}, {height}, {width},
                {oh}, {ow}, {padding[0]}, {padding[1]});
    """)


def _supports_depthwise_rows(x, weight, output_shape, stride, dilation):
    kh, kw = weight.shape[-2:]
    # Reuse input pixels across 4x2 output tiles for 3x3..9x9 stride-1
    # FP32/FP16/BF16 depthwise convolutions with full spatial grid parallelism.
    return (stride == dilation == (1, 1) and 9 <= kh * kw and max(kh, kw) <= 9
            and dtype_name(x.dtype) == dtype_name(weight.dtype) in ("float32", "float16", "bfloat16")
            and x._storage_is_contiguous() and weight._storage_is_contiguous()
            and x.shape[0] <= 65535 and x.shape[1] <= 65535
            and 4 <= output_shape[2] and output_shape[2] * output_shape[3] < (1 << 30)
            and x.shape[2] * x.shape[3] < (1 << 30)
            and x.numel() >= 4096)


_ACCUMULATE_HEADER = r"""
template <typename T>
__device__ __forceinline__ T jt_depthwise_accumulate(T weight, T input, T sum) {
    return sum + weight * input;
}
__device__ __forceinline__ float jt_depthwise_accumulate(
        float weight, float input, float sum) {
    return fmaf(weight, input, sum);
}
"""


# Conv1d can arrive as either NCL1 or NC1L. Both store one dense signal
# per plane. Skip 2-D tile division and the shared filter barrier for short
# filters. Keep signal forward accumulation in T and input gradients in FP32.
_SIGNAL_HEADER = _ACCUMULATE_HEADER + r"""
template <typename T, int K, bool Backward>
__global__ void depthwise_signal(const T* __restrict__ src,
        const T* __restrict__ filter, T* __restrict__ dst,
        int src_len, int dst_len, int pad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dst_len) return;
    const size_t plane = (size_t)blockIdx.z * gridDim.y + blockIdx.y;
    src += plane * src_len;
    filter += blockIdx.y * K;
    T sum = 0;
    float dx = 0.f;
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        const int p = i - pad + j;
        if ((unsigned)p < (unsigned)src_len) {
            if (Backward)
                dx = fmaf((float)src[p], (float)filter[K - 1 - j], dx);
            else
                sum = jt_depthwise_accumulate(filter[j], src[p], sum);
        }
    }
    dst[plane * dst_len + i] = Backward ? (T)dx : sum;
}
"""


def _signal_geometry(x, kernel, stride, padding, dilation):
    if (stride != (1, 1) or dilation != (1, 1)
            or dtype_name(x.dtype) not in ("float32", "float16", "bfloat16")):
        return None
    for axis in (0, 1):
        other = 1 - axis
        if (x.shape[2 + other] == kernel[other] == 1 and padding[other] == 0
                and 2 <= kernel[axis] <= 8 and x.shape[2 + axis] >= 64):
            return kernel[axis], padding[axis]
    return None


_KERNEL_DEPTHWISE_HEADER = _ACCUMULATE_HEADER + """
        template <typename T, typename Acc, bool BIAS,
            int filter_height,
            int filter_width,
            int stride_height,
            int stride_width>
        __global__ void KernelDepthwiseConv(
            const T *const __restrict__ input_data, const T *const __restrict__ filter_data,
            const T *const __restrict__ bias,
            const int batch_size, const int output_channels, const int output_height,
            const int output_width, const int input_channels,
            const int input_height, const int input_width,
            const int padding_height, const int padding_width,
            const int dilate_height, const int dilate_width,
            const int tiles_w, T *const __restrict__ output_data) {
            constexpr int kWeightSize = filter_height * filter_width;
            __shared__ alignas(T) unsigned char s_weight_raw[kWeightSize * sizeof(T)];
            T* s_weight = reinterpret_cast<T*>(s_weight_raw);
            const int batch = blockIdx.z;
            const int c_out = blockIdx.y;
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int bthreads = blockDim.x * blockDim.y;
            const T* weight = filter_data + c_out * kWeightSize;
            for (int i = tid; i < kWeightSize; i += bthreads) s_weight[i] = weight[i];
            __syncthreads();

            const int tile_x = blockIdx.x % tiles_w;
            const int tile_y = blockIdx.x / tiles_w;
            const int w_out = tile_x * blockDim.x + threadIdx.x;
            const int h_out = tile_y * blockDim.y + threadIdx.y;
            if (w_out >= output_width || h_out >= output_height) return;

            const size_t in_offset =
                ((size_t)batch * input_channels + c_out) * input_height * input_width;
            const int h_in_start = -padding_height + h_out * stride_height;
            const int w_in_start = -padding_width + w_out * stride_width;
            Acc value = BIAS ? static_cast<Acc>(bias[c_out]) : Acc(0);
            #pragma unroll
            for (int h_f = 0; h_f < filter_height; ++h_f) {
                const int h_in = h_in_start + h_f * dilate_height;
                if ((unsigned)h_in < (unsigned)input_height) {
                    const T* x_row = input_data + in_offset + (size_t)h_in * input_width;
                    #pragma unroll
                    for (int w_f = 0; w_f < filter_width; ++w_f) {
                        const int w_in = w_in_start + w_f * dilate_width;
                        if ((unsigned)w_in < (unsigned)input_width) {
                            value = jt_depthwise_accumulate(
                                static_cast<Acc>(s_weight[h_f * filter_width + w_f]),
                                static_cast<Acc>(x_row[w_in]), value);
                        }
                    }
                }
            }
            const size_t index =
                (((size_t)batch * output_channels + c_out) * output_height + h_out)
                * output_width + w_out;
            output_data[index] = static_cast<T>(value);
        }
        """


def depthwise_forward(x, weight, output_shape, stride, padding, dilation, bias=None):
    if _supports_depthwise_rows(x, weight, output_shape, stride, dilation):
        return _depthwise_forward_rows(x, weight, output_shape, padding, bias)
    Kh, Kw = weight.shape[-2:]
    signal = None if bias is not None else _signal_geometry(x, (Kh, Kw), stride, padding, dilation)
    if signal is not None:
        k, pad = signal
        return jt.code(output_shape, x.dtype, [x, weight], cuda_header=_SIGNAL_HEADER,
                       cuda_src=f"""
            const int length = out0_shape2 * out0_shape3;
            if (out0->num > 0)
                depthwise_signal<in0_type, {k}, false>
                    <<<dim3((int64_t(length) + 127) / 128, in0_shape1, in0_shape0), 128>>>(
                        in0_p, in1_p, out0_p, in0_shape2 * in0_shape3, length, {pad});
        """)
    # CUDA depthwise BF16 starts the FP32 dot product at the bias and
    # rounds once on store. Other dtypes keep their original accumulator.
    accumulator = "float" if dtype_name(x.dtype) == "bfloat16" else "input_type"
    inputs = [x, weight] if bias is None else [x, weight, bias]
    return jt.code(
            output_shape,
            x.dtype,
            inputs,
            cuda_header=_KERNEL_DEPTHWISE_HEADER,
        cuda_src=f"""
            @alias(input, in0)
            @alias(filter, in1)
            @alias(output, out)

            const int batch_size = input_shape0;
            const int input_channels = input_shape1;
            const int input_height = input_shape2;
            const int input_width = input_shape3;
            const int output_channels = output_shape1;
            const int output_height = output_shape2;
            const int output_width = output_shape3;
            const int ksize_height = {Kh};
            const int ksize_width = {Kw};
            const int stride_height = {stride[0]};
            const int stride_width = {stride[1]};
            const int padding_height = {padding[0]};
            const int padding_width = {padding[1]};
            const int dilate_height = {dilation[0]};
            const int dilate_width = {dilation[1]};

            if (output->num > 0) {{
                const int tx = std::min(32, output_width);
                const int ty = std::min(std::max(256 / tx, 1), output_height);
                const int tiles_w = (output_width + tx - 1) / tx;
                const int tiles_h = (output_height + ty - 1) / ty;
                dim3 threads(tx, ty, 1);
                dim3 grid(tiles_w * tiles_h, output_channels, batch_size);
                KernelDepthwiseConv<
                    input_type, {accumulator}, {str(bias is not None).lower()},
                    ksize_height, ksize_width, stride_height, stride_width>
                <<<grid, threads>>>(
                    input_p, filter_p, {"in2_p" if bias is not None else "nullptr"},
                    batch_size, output_channels, output_height,
                    output_width, input_channels, input_height, input_width,
                    padding_height, padding_width, dilate_height,
                    dilate_width, tiles_w, output_p);
            }}
        """
        )


_DEPTHWISE_BACKWARD_HEADER = """
    #include <type_traits>

    template <typename T, int KH, int KW, int ROWS>
    __global__ void depthwise_input_grad_reuse_rows(
            const T* __restrict__ grad_out, const T* __restrict__ weight,
            T* __restrict__ grad_in,
            int channels, int oh, int ow,
            int ih, int iw, int in_ph, int in_pw) {
        const int item = blockIdx.x * blockDim.x + threadIdx.x;
        const int column_tiles = (iw + 1) / 2;
        const int row = (item / column_tiles) * ROWS;
        if (row >= ih) return;
        const int column = (item % column_tiles) * 2;
        const int channel = blockIdx.y;
        const size_t plane = (size_t)blockIdx.z * channels + channel;
        grad_out += plane * oh * ow;
        grad_in += plane * ih * iw;
        weight += channel * KH * KW;
        float filter[KH * KW];
        #pragma unroll
        for (int i = 0; i < KH * KW; ++i)
            filter[i] = static_cast<float>(weight[KH * KW - 1 - i]);

        float result[ROWS][2] = {};
        #pragma unroll
        for (int i = 0; i < KH + ROWS - 1; ++i) {
            const int h = row - in_ph + i;
            if ((unsigned)h >= (unsigned)oh) continue;
            #pragma unroll
            for (int j = 0; j <= KW; ++j) {
                const int w = column - in_pw + j;
                if ((unsigned)w >= (unsigned)ow) continue;
                const float pixel = static_cast<float>(grad_out[h * ow + w]);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    if (i >= r && i < r + KH) {
                        if (j < KW)
                            result[r][0] = fmaf(filter[(i - r) * KW + j], pixel, result[r][0]);
                        if (j > 0)
                            result[r][1] = fmaf(filter[(i - r) * KW + j - 1], pixel, result[r][1]);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row + r < ih) {
                T* pair = grad_in + (row + r) * iw + column;
                pair[0] = static_cast<T>(result[r][0]);
                if (column + 1 < iw)
                    pair[1] = static_cast<T>(result[r][1]);
            }
        }
    }

    // Spatially-tiled CUDA kernel to compute depthwise convolution backprop w.r.t. input.
    template <typename T,
        int filter_height,
        int filter_width,
        int stride_height,
        int stride_width>
    __global__ void KernelDepthwiseConvInputGradCFilter(
        const T *const __restrict__ input_data, const T *const __restrict__ output_grad_data,
        const T *const __restrict__ filter_data, const int batch_size,
        const int output_channels, const int output_height,
        const int output_width, const int input_channels,
        const int input_height, const int input_width,
        const int padding_height, const int padding_width,
        const int dilate_height, const int dilate_width,
        const int tiles_w, T *const __restrict__ input_grad_data) {
        constexpr int kWeightSize = filter_height * filter_width;
        __shared__ alignas(T) unsigned char s_weight_raw[kWeightSize * sizeof(T)];
        T* s_weight = reinterpret_cast<T*>(s_weight_raw);
        const int batch = blockIdx.z;
        const int c_in = blockIdx.y;
        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const int bthreads = blockDim.x * blockDim.y;
        const T* weight = filter_data + c_in * kWeightSize;
        for (int i = tid; i < kWeightSize; i += bthreads)
            s_weight[i] = weight[kWeightSize - 1 - i];
        __syncthreads();

        const int tile_x = blockIdx.x % tiles_w;
        const int tile_y = blockIdx.x / tiles_w;
        const int w_in = tile_x * blockDim.x + threadIdx.x;
        const int h_in = tile_y * blockDim.y + threadIdx.y;
        if (w_in >= input_width || h_in >= input_height) return;

        const int h_out_start = h_in - (filter_height - 1) * dilate_height + padding_height;
        const int w_out_start = w_in - (filter_width - 1) * dilate_width + padding_width;
        const size_t grad_base =
            ((size_t)batch * output_channels + c_in) * output_height * output_width;
        float value = 0.f;
        #pragma unroll
        for (int h_f = 0; h_f < filter_height; ++h_f) {
            const int h_out = h_out_start + h_f * dilate_height;
            if (h_out >= 0 && (stride_height == 1 || (h_out % stride_height == 0))) {
                const int s_h_out = stride_height == 1 ? h_out : (h_out / stride_height);
                if (s_h_out < output_height) {
                    const T* g_row = output_grad_data + grad_base + (size_t)s_h_out * output_width;
                    #pragma unroll
                    for (int w_f = 0; w_f < filter_width; ++w_f) {
                        const int w_out = w_out_start + w_f * dilate_width;
                        if (w_out >= 0 && (stride_width == 1 || (w_out % stride_width == 0))) {
                            const int s_w_out = stride_width == 1 ? w_out : (w_out / stride_width);
                            if (s_w_out < output_width) {
                                value = fmaf(
                                    static_cast<float>(g_row[s_w_out]),
                                    static_cast<float>(s_weight[h_f * filter_width + w_f]),
                                    value);
                            }
                        }
                    }
                }
            }
        }
        const size_t index =
            (((size_t)batch * input_channels + c_in) * input_height + h_in)
            * input_width + w_in;
        input_grad_data[index] = static_cast<T>(value);
    }

    // One block per (c, kh, kw) with 1D parallel (N, OH, OW) reduction in FP32/FP64
    // and a single direct store (zero cudaMemsetAsync, zero atomicAdd).
    template <typename T>
    __global__ void KernelDepthwiseConvFilterGrad(
        const T* __restrict__ output_grad_data, const T* __restrict__ input_data, const int num,
        const int output_channels, const int output_height, const int output_width,
        const int input_channels, const int input_height, const int input_width,
        const int filter_height,
        const int filter_width, const int stride_height, const int stride_width,
        const int padding_height, const int padding_width, const int dilate_height,
        const int dilate_width, T* __restrict__ filter_grad_data) {
        using AccT = typename std::conditional<sizeof(T) == 8, double, float>::type;
        const int kernel_id = blockIdx.z;
        const int kh = blockIdx.y;
        const int kw = blockIdx.x;
        const int gbid = (kernel_id * filter_height + kh) * filter_width + kw;
        const int kernel_h = kh * dilate_height - padding_height;
        const int kernel_w = kw * dilate_width - padding_width;
        const int64_t oHW = (int64_t)output_height * output_width;
        const int64_t iHW = (int64_t)input_height * input_width;
        const int64_t total_pixels = (int64_t)num * oHW;

        AccT s = AccT(0);
        for (int64_t idx = threadIdx.x; idx < total_pixels; idx += blockDim.x) {
            // Avoid divmod for single signals without changing the reduction tree.
            const int bid = num == 1 ? 0 : (int)(idx / oHW);
            const int rem = (int)(idx - (int64_t)bid * oHW);
            const int image_h = output_width == 1 ? rem : (output_height == 1 ? 0 : rem / output_width);
            const int image_w = rem - image_h * output_width;
            const int image_hk = image_h * stride_height + kernel_h;
            const int image_wk = image_w * stride_width + kernel_w;
            if ((unsigned)image_hk < (unsigned)input_height
                && (unsigned)image_wk < (unsigned)input_width) {
                const size_t g_off = ((size_t)bid * output_channels + kernel_id) * oHW + rem;
                const size_t i_off = ((size_t)bid * input_channels + kernel_id) * iHW
                    + (size_t)image_hk * input_width + image_wk;
                s += static_cast<AccT>(output_grad_data[g_off])
                   * static_cast<AccT>(input_data[i_off]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, off);
        __shared__ AccT warp_sums[32];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int nwarps = blockDim.x >> 5;
        if (lane == 0) warp_sums[warp] = s;
        __syncthreads();
        if (warp == 0) {
            AccT total = lane < nwarps ? warp_sums[lane] : AccT(0);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                total += __shfl_down_sync(0xffffffffu, total, off);
            if (lane == 0) filter_grad_data[gbid] = static_cast<T>(total);
        }
    }
        """
_DEPTHWISE_BACKWARD_SIGNAL_HEADER = _SIGNAL_HEADER + _DEPTHWISE_BACKWARD_HEADER


def depthwise_backward(x, weight, grad, kernel_size, stride, padding, dilation,
                       *, need_dx=True, need_dw=True):
    Kh, Kw = kernel_size
    if not need_dx and not need_dw:
        return [None, None]
    out_shapes = []
    out_dtypes = []
    if need_dx:
        out_shapes.append(x.shape)
        out_dtypes.append(x.dtype)
    if need_dw:
        out_shapes.append(weight.shape)
        out_dtypes.append(weight.dtype)
    dx_alias = "@alias(input_grad, out0)" if need_dx else ""
    dw_alias = "@alias(filter_grad, out1)" if (need_dx and need_dw) else ("@alias(filter_grad, out0)" if need_dw else "")
    use_dx_rows = (
        need_dx and stride == dilation == (1, 1)
        and 9 <= Kh * Kw and max(Kh, Kw) <= 9
        and dtype_name(x.dtype) == dtype_name(weight.dtype) == dtype_name(grad.dtype)
            in ("float32", "float16", "bfloat16")
        and x._storage_is_contiguous() and weight._storage_is_contiguous()
        and grad._storage_is_contiguous()
        and x.shape[0] <= 65535 and x.shape[1] <= 65535
        and 4 <= x.shape[2] and x.shape[2] * x.shape[3] < (1 << 30)
        and grad.shape[2] * grad.shape[3] < (1 << 30)
        and x.numel() >= 4096
    )
    signal = _signal_geometry(x, kernel_size, stride, padding, dilation)
    if need_dx and signal is not None:
        k, pad = signal
        dx_launch = f"""
        const int length = input_height * input_width;
        if (input_grad->num > 0)
            depthwise_signal<input_type, {k}, true>
                <<<dim3((int64_t(length) + 127) / 128, input_channels, batch_size), 128>>>(
                    output_grad_p, filter_p, input_grad_p,
                    output_height * output_width, length, {k - 1 - pad});
        """
    elif use_dx_rows:
        dx_rows = 4 if x.shape[2] >= 8 else 2
        dx_launch = f"""
        if (input_grad->num > 0) {{
            const int dx_items = ((input_height + {dx_rows} - 1) / {dx_rows}) * ((input_width + 1) / 2);
            const int dx_threads = dx_items <= 64 ? 32 : 128;
            const int dx_blocks = (dx_items + dx_threads - 1) / dx_threads;
            depthwise_input_grad_reuse_rows<input_type, ksize_height, ksize_width, {dx_rows}>
                <<<dim3(dx_blocks, input_channels, batch_size), dx_threads>>>(
                    output_grad_p, filter_p, input_grad_p,
                    input_channels, output_height, output_width,
                    input_height, input_width,
                    ksize_height - 1 - padding_height, ksize_width - 1 - padding_width);
        }}
        """
    elif need_dx:
        dx_launch = """
        if (input_grad->num > 0) {
            const int tx = std::min(32, input_width);
            const int ty = std::min(std::max(256 / tx, 1), input_height);
            const int tiles_w = (input_width + tx - 1) / tx;
            const int tiles_h = (input_height + ty - 1) / ty;
            dim3 threads(tx, ty, 1);
            dim3 grid(tiles_w * tiles_h, input_channels, batch_size);
            KernelDepthwiseConvInputGradCFilter<
                input_type, ksize_height, ksize_width,
                stride_height, stride_width>
                <<<grid, threads, 0>>>(
                input_p, output_grad_p, filter_p, batch_size,
                output_channels, output_height, output_width, input_channels,
                input_height, input_width, padding_height,
                padding_width, dilate_height, dilate_width, tiles_w, input_grad_p);
        }
        """
    else:
        dx_launch = ""
    dw_launch = """
        if (filter_grad->num > 0) {
            const int64_t total_pixels = (int64_t)batch_size * output_height * output_width;
            const int fthreads = total_pixels < 64 ? 32 : (total_pixels < 128 ? 64 : 256);
            dim3 fgrid(ksize_width, ksize_height, output_channels);
            KernelDepthwiseConvFilterGrad<input_type><<<fgrid, fthreads, 0>>>(
                output_grad_p, input_p, batch_size, output_channels,
                output_height, output_width, input_channels, input_height,
                input_width, ksize_height, ksize_width,
                stride_height, stride_width, padding_height, padding_width,
                dilate_height, dilate_width, filter_grad_p);
        }
    """ if need_dw else ""
    res = jt.code(out_shapes, out_dtypes, [x, weight, grad],
        cuda_header=(_DEPTHWISE_BACKWARD_SIGNAL_HEADER if signal is not None else _DEPTHWISE_BACKWARD_HEADER),
    cuda_src=f"""
        @alias(input, in0)
        @alias(filter, in1)
        @alias(output_grad, in2)
        {dx_alias}
        {dw_alias}

        const int batch_size = input_shape0;
        const int input_channels = input_shape1;
        const int input_height = input_shape2;
        const int input_width = input_shape3;
        const int output_channels = output_grad_shape1;
        const int output_height = output_grad_shape2;
        const int output_width = output_grad_shape3;
        const int ksize_height = {Kh};
        const int ksize_width = {Kw};
        const int stride_height = {stride[0]};
        const int stride_width = {stride[1]};
        const int padding_height = {padding[0]};
        const int padding_width = {padding[1]};
        const int dilate_height = {dilation[0]};
        const int dilate_width = {dilation[1]};
        {dx_launch}
        {dw_launch}
    """
    )
    if need_dx and need_dw:
        return res
    if need_dx:
        return [res[0], None]
    return [None, res[0]]
