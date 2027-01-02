"""Fused CUDA forward and backward for RoI Align."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.flags import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import register_kernel


_HEADER = r"""
namespace jittor {
template<class T>
__device__ static inline T roi_coordinate(T value) { return value; }

__device__ static inline float roi_coordinate(float16 value) { return float(value); }

// Match the CUDA reference's contraction points independently of build flags.
__device__ static inline float roi_multiply_add(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
__device__ static inline double roi_multiply_add(double a, double b, double c) {
    return __fma_rn(a, b, c);
}
__device__ static inline float16 roi_multiply_add(float16 a, float16 b, float16 c) {
    return __hadd_rn(__hmul_rn(a, b), c);
}

// Each thread handles the same bin in V channel planes. Separate the
// planes by C/V so each warp still reads and writes consecutive bins.
template<int V, int Ratio, class Index, class T, class Storage>
__global__ static void roi_align_forward(
        const Storage* __restrict__ features, const Storage* __restrict__ boxes,
        Storage* __restrict__ output, int batch, int channels, int height, int width,
        int64_t rois, int pooled_h, int pooled_w, int64_t bins_per_roi, T scale,
        int sampling_ratio, bool aligned) {
    const int64_t start = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    const int64_t plane = int64_t(height) * width;
    const int64_t input_step = (channels / V) * plane;
    const int64_t output_step = bins_per_roi / V;
    for (int64_t roi = blockIdx.y; roi < rois; roi += gridDim.y) {
        const auto* box = boxes + roi * 5;
        const int image_index = int(roi_coordinate(T(box[0])));
        const T shift = aligned ? T(0.5f) : T(0);
        const T x0 = roi_multiply_add(T(box[1]), scale, -shift);
        const T y0 = roi_multiply_add(T(box[2]), scale, -shift);
        const T x1 = roi_multiply_add(T(box[3]), scale, -shift);
        const T y1 = roi_multiply_add(T(box[4]), scale, -shift);
        T extent_x = x1 - x0, extent_y = y1 - y0;
        if (!aligned) {
            if (extent_x < T(1)) extent_x = T(1);
            if (extent_y < T(1)) extent_y = T(1);
        }
        const T bin_h = extent_y / T(pooled_h), bin_w = extent_x / T(pooled_w);
        const int ratio = Ratio ? Ratio : sampling_ratio;
        const int ny = ratio > 0 ? ratio : int(ceil(roi_coordinate(bin_h)));
        const int nx = ratio > 0 ? ratio : int(ceil(roi_coordinate(bin_w)));
        for (int64_t bin = start; bin < output_step; bin += stride) {
            auto* value = output + roi * bins_per_roi + bin;
            if (image_index < 0 || image_index >= batch || ny <= 0 || nx <= 0) {
                #pragma unroll
                for (int v = 0; v < V; ++v) value[v * output_step] = Storage(0);
                continue;
            }
            const Index row = Index(bin) / Index(pooled_w);
            const int pw = Index(bin) % Index(pooled_w);
            const int ph = row % Index(pooled_h);
            const int channel = row / Index(pooled_h);
            const auto* image = features + (int64_t(image_index) * channels + channel) * plane;
            const T y_base = roi_multiply_add(T(ph), bin_h, y0);
            const T x_base = roi_multiply_add(T(pw), bin_w, x0);
            T sum[V];
            #pragma unroll
            for (int v = 0; v < V; ++v) sum[v] = T(0);
            for (int iy = 0; iy < ny; ++iy) {
                const T y = y_base + T(iy + 0.5f) * bin_h / T(ny);
                const auto fy = roi_coordinate(y);
                if (fy < -1 || fy > height) continue;
                const T cy = fy > 0 ? y : T(0);
                const int yl = min(int(roi_coordinate(cy)), height - 1);
                const int yh = min(yl + 1, height - 1);
                const T dy = yl == yh ? T(0) : cy - T(yl);
                const T hy = T(1) - dy;
                const auto* row0 = image + int64_t(yl) * width;
                const auto* row1 = image + int64_t(yh) * width;
                for (int ix = 0; ix < nx; ++ix) {
                    const T x = x_base + T(ix + 0.5f) * bin_w / T(nx);
                    const auto fx = roi_coordinate(x);
                    if (fx < -1 || fx > width) continue;
                    // An out-of-range axis takes precedence over a NaN on the other.
                    if (isnan(fy) || isnan(fx)) {
                        #pragma unroll
                        for (int v = 0; v < V; ++v) sum[v] = T(NAN);
                        continue;
                    }
                    const T cx = fx > 0 ? x : T(0);
                    const int xl = min(int(roi_coordinate(cx)), width - 1);
                    const int xh = min(xl + 1, width - 1);
                    const T dx = xl == xh ? T(0) : cx - T(xl);
                    const T hx = T(1) - dx;
                    const T w00 = hy * hx, w01 = hy * dx, w10 = dy * hx, w11 = dy * dx;
                    #pragma unroll
                    for (int v = 0; v < V; ++v) {
                        const auto* a = row0 + v * input_step;
                        const auto* b = row1 + v * input_step;
                        const T top = roi_multiply_add(w01, T(__ldg(a + xh)), w00 * T(__ldg(a + xl)));
                        const T partial = roi_multiply_add(w10, T(__ldg(b + xl)), top);
                        sum[v] += roi_multiply_add(w11, T(__ldg(b + xh)), partial);
                    }
                }
            }
            #pragma unroll
            for (int v = 0; v < V; ++v)
                value[v * output_step] = Storage(sum[v] / T(int64_t(ny) * nx));
        }
    }
}

template<int V, int Ratio, class Index, class T, class Storage, class Accum>
__global__ static void roi_align_backward(
        const Storage* __restrict__ grad_output, const Storage* __restrict__ boxes,
        Accum* __restrict__ grad_input, int batch, int channels, int height, int width,
        int64_t rois, int pooled_h, int pooled_w, int64_t bins_per_roi, T scale,
        int sampling_ratio, bool aligned) {
    const int64_t start = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    const int64_t plane = int64_t(height) * width;
    const int64_t input_step = (channels / V) * plane;
    const int64_t output_step = bins_per_roi / V;
    for (int64_t roi = blockIdx.y; roi < rois; roi += gridDim.y) {
        const auto* box = boxes + roi * 5;
        const int image_index = int(roi_coordinate(T(box[0])));
        if (image_index < 0 || image_index >= batch) continue;
        const T shift = aligned ? T(0.5f) : T(0);
        const T x0 = roi_multiply_add(T(box[1]), scale, -shift);
        const T y0 = roi_multiply_add(T(box[2]), scale, -shift);
        const T x1 = roi_multiply_add(T(box[3]), scale, -shift);
        const T y1 = roi_multiply_add(T(box[4]), scale, -shift);
        T extent_x = x1 - x0, extent_y = y1 - y0;
        if (!aligned) {
            if (extent_x < T(1)) extent_x = T(1);
            if (extent_y < T(1)) extent_y = T(1);
        }
        const T bin_h = extent_y / T(pooled_h), bin_w = extent_x / T(pooled_w);
        const int ratio = Ratio ? Ratio : sampling_ratio;
        const int ny = ratio > 0 ? ratio : int(ceil(roi_coordinate(bin_h)));
        const int nx = ratio > 0 ? ratio : int(ceil(roi_coordinate(bin_w)));
        if (ny <= 0 || nx <= 0) continue;
        const Accum inv_count = Accum(1) / Accum(int64_t(ny) * nx);
        for (int64_t bin = start; bin < output_step; bin += stride) {
            const auto* grad_val = grad_output + roi * bins_per_roi + bin;
            Accum g[V];
            bool any_nonzero = false;
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                g[v] = Accum(grad_val[v * output_step]) * inv_count;
                if (g[v] != Accum(0)) any_nonzero = true;
            }
            if (!any_nonzero) continue;
            const Index row = Index(bin) / Index(pooled_w);
            const int pw = Index(bin) % Index(pooled_w);
            const int ph = row % Index(pooled_h);
            const int channel = row / Index(pooled_h);
            Accum* image = grad_input + (int64_t(image_index) * channels + channel) * plane;
            const T y_base = roi_multiply_add(T(ph), bin_h, y0);
            const T x_base = roi_multiply_add(T(pw), bin_w, x0);
            for (int iy = 0; iy < ny; ++iy) {
                const T y = y_base + T(iy + 0.5f) * bin_h / T(ny);
                const auto fy = roi_coordinate(y);
                if (fy < -1 || fy > height || isnan(fy)) continue;
                const T cy = fy > 0 ? y : T(0);
                const int yl = min(int(roi_coordinate(cy)), height - 1);
                const int yh = min(yl + 1, height - 1);
                const T dy = yl == yh ? T(0) : cy - T(yl);
                const T hy = T(1) - dy;
                Accum* row0 = image + int64_t(yl) * width;
                Accum* row1 = image + int64_t(yh) * width;
                for (int ix = 0; ix < nx; ++ix) {
                    const T x = x_base + T(ix + 0.5f) * bin_w / T(nx);
                    const auto fx = roi_coordinate(x);
                    if (fx < -1 || fx > width || isnan(fx)) continue;
                    const T cx = fx > 0 ? x : T(0);
                    const int xl = min(int(roi_coordinate(cx)), width - 1);
                    const int xh = min(xl + 1, width - 1);
                    const T dx = xl == xh ? T(0) : cx - T(xl);
                    const T hx = T(1) - dx;
                    const Accum w00 = Accum(hy * hx), w01 = Accum(hy * dx);
                    const Accum w10 = Accum(dy * hx), w11 = Accum(dy * dx);
                    #pragma unroll
                    for (int v = 0; v < V; ++v) {
                        Accum* a = row0 + v * input_step;
                        Accum* b = row1 + v * input_step;
                        const Accum gv = g[v];
                        atomicAdd(a + xl, gv * w00);
                        atomicAdd(a + xh, gv * w01);
                        atomicAdd(b + xl, gv * w10);
                        atomicAdd(b + xh, gv * w11);
                    }
                }
            }
        }
    }
}
}  // namespace jittor
"""

_LAUNCH = r"""
    // TorchVision's half kernel rounds the intermediate arithmetic in half.
    // Bfloat16 inputs use float coordinates, weights and accumulation.
    using Math = typename std::conditional<
        std::is_same<in0_type, bfloat16>::value, float, in0_type>::type;
    const int64_t area = int64_t(out0_shape2) * out0_shape3;
    const int64_t bins = int64_t(out0_shape1) * area;
    const int ratio = int(data["sampling_ratio"]);
    // Small pools need enough blocks to hide load latency. Wider tiles pay
    // off for larger pools and for compute-bound double precision.
    const bool wide = area >= 128 || std::is_same<Math, double>::value;
    const bool tile = bins <= UINT32_MAX && bins >= 512 && out0_shape1 % 2 == 0
                      && bins * out0_shape0 >= 65536;
    const int lanes = !tile ? 1 : (wide && out0_shape1 % 4 == 0 ? 4 : 2);
    const int threads = tile && std::is_same<in0_type, float>::value ? 256 : 128;
    const int64_t work = bins / lanes;
    const dim3 blocks(std::min<int64_t>((work + threads - 1) / threads, 65535),
                      std::min<int64_t>(out0_shape0, 65535));
    auto launch = [&](auto kernel) {
        kernel<<<blocks, threads>>>(
            in0_p, in1_p, out0_p, in0_shape0, in0_shape1, in0_shape2, in0_shape3,
            out0_shape0, out0_shape2, out0_shape3, bins, Math(data["spatial_scale"]),
            ratio, bool(data["aligned"]));
    };
    if (bins > UINT32_MAX)
        launch(roi_align_forward<1, 0, int64_t, Math, in0_type>);
    else if (lanes == 1) {
        if (ratio == 1)
            launch(roi_align_forward<1, 1, uint32_t, Math, in0_type>);
        else
            launch(roi_align_forward<1, 0, uint32_t, Math, in0_type>);
    } else if (lanes == 2) {
        if (ratio == 2)
            launch(roi_align_forward<2, 2, uint32_t, Math, in0_type>);
        else
            launch(roi_align_forward<2, 0, uint32_t, Math, in0_type>);
    } else if (ratio == 2)
        launch(roi_align_forward<4, 2, uint32_t, Math, in0_type>);
    else
        launch(roi_align_forward<4, 0, uint32_t, Math, in0_type>);
    CHECK(0 == cudaGetLastError());
"""


_BACKWARD_LAUNCH = r"""
    CHECK(cudaMemsetAsync(out0_p, 0, out0->size, 0) == cudaSuccess);
    if (in0_shape0 > 0) {
        using Math = typename std::conditional<
            std::is_same<in0_type, bfloat16>::value, float, in0_type>::type;
        const int64_t area = int64_t(in0_shape2) * in0_shape3;
        const int64_t bins = int64_t(in0_shape1) * area;
        const int ratio = int(data["sampling_ratio"]);
        const bool wide = area >= 128 || std::is_same<Math, double>::value;
        const bool tile = bins <= UINT32_MAX && bins >= 512 && in0_shape1 % 2 == 0
                          && bins * in0_shape0 >= 65536;
        const int lanes = !tile ? 1 : (wide && in0_shape1 % 4 == 0 ? 4 : 2);
        const int threads = tile && std::is_same<in0_type, float>::value ? 256 : 128;
        const int64_t work = bins / lanes;
        const dim3 blocks(std::min<int64_t>((work + threads - 1) / threads, 65535),
                          std::min<int64_t>(in0_shape0, 65535));
        auto launch = [&](auto kernel) {
            kernel<<<blocks, threads>>>(
                in0_p, in1_p, out0_p, out0_shape0, out0_shape1, out0_shape2, out0_shape3,
                in0_shape0, in0_shape2, in0_shape3, bins, Math(data["spatial_scale"]),
                ratio, bool(data["aligned"]));
        };
        if (bins > UINT32_MAX)
            launch(roi_align_backward<1, 0, int64_t, Math, in0_type, out0_type>);
        else if (lanes == 1) {
            if (ratio == 1)
                launch(roi_align_backward<1, 1, uint32_t, Math, in0_type, out0_type>);
            else
                launch(roi_align_backward<1, 0, uint32_t, Math, in0_type, out0_type>);
        } else if (lanes == 2) {
            if (ratio == 2)
                launch(roi_align_backward<2, 2, uint32_t, Math, in0_type, out0_type>);
            else
                launch(roi_align_backward<2, 0, uint32_t, Math, in0_type, out0_type>);
        } else if (ratio == 2)
            launch(roi_align_backward<4, 2, uint32_t, Math, in0_type, out0_type>);
        else
            launch(roi_align_backward<4, 0, uint32_t, Math, in0_type, out0_type>);
        CHECK(0 == cudaGetLastError());
    }
"""


def _roi_align_forward_code(features, boxes, output_size, spatial_scale, sampling_ratio, aligned):
    target_dtype = _dtype_name(features.dtype)
    if _dtype_name(boxes.dtype) != target_dtype:
        boxes = boxes.cast(target_dtype)
    shape = (boxes.shape[0], features.shape[1], *output_size)
    return jt.code(shape, target_dtype, [features.contiguous(), boxes.contiguous()],
                   cuda_header=_HEADER, cuda_src=_LAUNCH, backend="cuda",
                   data=dict(spatial_scale=float(spatial_scale),
                             sampling_ratio=float(sampling_ratio),
                             aligned=float(aligned)))


def _roi_align_backward_code(grad_y, boxes, input_shape, input_dtype,
                             spatial_scale, sampling_ratio, aligned):
    target_dtype = _dtype_name(input_dtype)
    boxes_dtype = _dtype_name(boxes.dtype)
    if _dtype_name(grad_y.dtype) != boxes_dtype:
        grad_y = grad_y.cast(boxes_dtype)
    accum_dtype = "float64" if target_dtype == "float64" else "float32"
    grad_x = jt.code(input_shape, accum_dtype,
                     [grad_y.contiguous(), boxes.contiguous()],
                     cuda_header=_HEADER, cuda_src=_BACKWARD_LAUNCH, backend="cuda",
                     data=dict(spatial_scale=float(spatial_scale),
                               sampling_ratio=float(sampling_ratio),
                               aligned=float(aligned)))
    if target_dtype != accum_dtype:
        return grad_x.cast(target_dtype)
    return grad_x


class RoIAlignBwdCUDA(jt.Function):
    def __init__(self, input_shape, input_dtype, output_size, spatial_scale,
                 sampling_ratio, aligned):
        self.input_shape = tuple(int(s) for s in input_shape)
        self.input_dtype = _dtype_name(input_dtype)
        self.output_size = tuple(output_size)
        self.spatial_scale = float(spatial_scale)
        self.sampling_ratio = int(sampling_ratio)
        self.aligned = bool(aligned)

    def execute(self, grad_y, boxes):
        self.saved_boxes = boxes.stop_grad()
        return _roi_align_backward_code(
            grad_y, boxes, self.input_shape, self.input_dtype,
            self.spatial_scale, self.sampling_ratio, self.aligned)

    def grad(self, grad_grad_x):
        if grad_grad_x is None:
            return None, None
        if _dtype_name(grad_grad_x.dtype) != self.input_dtype:
            grad_grad_x = grad_grad_x.cast(self.input_dtype)
        # RoI Align is linear in its input features, so the VJP of its
        # backward pass is forward RoI Align applied to grad_grad_x.
        grad_grad_y = RoIAlignCUDA(
            self.output_size, self.spatial_scale,
            self.sampling_ratio, self.aligned)(grad_grad_x, self.saved_boxes)
        return grad_grad_y, None


class RoIAlignCUDA(jt.Function):
    def __init__(self, output_size, spatial_scale, sampling_ratio, aligned):
        self.output_size = tuple(output_size)
        self.spatial_scale = float(spatial_scale)
        self.sampling_ratio = int(sampling_ratio)
        self.aligned = bool(aligned)

    def execute(self, features, boxes):
        self.input_shape = tuple(int(s) for s in features.shape)
        self.input_dtype = _dtype_name(features.dtype)
        self.saved_boxes = boxes.stop_grad()
        return _roi_align_forward_code(
            features, boxes, self.output_size, self.spatial_scale,
            self.sampling_ratio, self.aligned)

    def grad(self, grad_y):
        if grad_y is None:
            return None, None
        if _dtype_name(grad_y.dtype) != self.input_dtype:
            grad_y = grad_y.cast(self.input_dtype)
        grad_x = RoIAlignBwdCUDA(
            self.input_shape, self.input_dtype, self.output_size,
            self.spatial_scale, self.sampling_ratio, self.aligned)(
                grad_y, self.saved_boxes)
        return grad_x, None


def _supports(features, boxes, output_size, spatial_scale, sampling_ratio, aligned):
    return True


def _roi_align_cuda(features, boxes, output_size, spatial_scale, sampling_ratio, aligned):
    if not _output_requires_grad(features):
        out = _roi_align_forward_code(
            features, boxes, output_size, spatial_scale, sampling_ratio, aligned)
        return _stop_grad_outputs(out)
    return RoIAlignCUDA(output_size, spatial_scale, sampling_ratio, aligned)(features, boxes)


register_kernel("vision.roi_align", "cuda", _roi_align_cuda,
                dtypes={"float16", "bfloat16", "float32", "float64"}, supports=_supports)
