"""CUDA softmax kernels owned by the neural-network backend domain."""

import math
import weakref
import jittor as jt
from jittor import nn
from functools import lru_cache, wraps
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._runtime.backend_libraries import library_resource
from jittor._runtime.dispatch import backend_op, optional_kernel, select_kernel
from .higher_order import requested_by_torch_autograd

_BACKEND_SOFTMAX = backend_op("softmax")


_MASKED_ROW_SOFTMAX_HEADER = r"""
__device__ __forceinline__ static float score_reduce(float value, bool maximum) {
    __shared__ float groups[4];
    __shared__ float result;
    const int lane = threadIdx.x & 31;
    const int group = threadIdx.x >> 5;
    for (int offset = 16; offset; offset /= 2) {
        const float other = __shfl_down_sync(0xffffffff, value, offset);
        value = maximum ? fmaxf(value, other) : value + other;
    }
    if (lane == 0) groups[group] = value;
    __syncthreads();
    if (threadIdx.x == 0)
        result = maximum
            ? fmaxf(fmaxf(groups[0], groups[1]), fmaxf(groups[2], groups[3]))
            : (groups[0] + groups[1]) + (groups[2] + groups[3]);
    __syncthreads();
    return result;
}

__device__ __forceinline__ static long long score_row_offset(
        int batch, int head, int query, int4 dims) {
    long long offset = dims.x == 1 ? 0 : batch;
    offset = offset * dims.y + (dims.y == 1 ? 0 : head);
    offset = offset * dims.z + (dims.z == 1 ? 0 : query);
    return offset * dims.w;
}

template <bool Project>
__global__ static void masked_row_softmax(
        const float* scores, const bool* mask, const float* bias, float* probabilities,
        int heads, int queries, int keys, longlong4 mask_strides, int4 bias_shape,
        float scale, float fill, bool invert_mask, const float* values,
        longlong4 value_strides, int columns) {
    const int row = blockIdx.x;
    const int batch = row / (heads * queries);
    const int head = (row / queries) % heads;
    const int query = row % queries;
    const bool* mask_row = mask
        + batch * mask_strides.x + head * mask_strides.y + query * mask_strides.z;
    const float* bias_row = bias + score_row_offset(batch, head, query, bias_shape);
    const long long base = (long long)row * keys;
    extern __shared__ float weights[];
    float maximum = -INFINITY;
    for (int k = threadIdx.x; k < keys; k += blockDim.x) {
        float score = (mask_row[k * mask_strides.w] != invert_mask)
            ? fill : scores[base + k] * scale;
        score += bias_row[bias_shape.w == 1 ? 0 : k];
        weights[k] = score;
        maximum = fmaxf(maximum, score);
    }
    maximum = score_reduce(maximum, true);
    float sum = 0.f;
    for (int k = threadIdx.x; k < keys; k += blockDim.x) {
        const float weight = expf(weights[k] - maximum);
        weights[k] = weight;
        sum += weight;
    }
    sum = score_reduce(sum, false);
    if (!Project) {
        for (int k = threadIdx.x; k < keys; k += blockDim.x)
            probabilities[base + k] = weights[k] / sum;
        return;
    }
    for (int k = threadIdx.x; k < keys; k += blockDim.x)
        weights[k] /= sum;
    __syncthreads();

    // Each warp reads adjacent value channels; the four warps divide the
    // reduction over keys and combine their FP32 partial sums in shared memory.
    const int lane = threadIdx.x & 31;
    const int group = threadIdx.x >> 5;
    const int col = blockIdx.y * 32 + lane;
    const float* value = values + batch * value_strides.x + head * value_strides.y + col;
    float product = 0.f;
    if (col < columns)
        for (int k = group; k < keys; k += 4)
            product = fmaf(weights[k], value[k * value_strides.z], product);
    __shared__ float partial[4][32];
    partial[group][lane] = product;
    __syncthreads();
    if (group == 0 && col < columns)
        probabilities[(long long)row * columns + col] =
            (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
}
"""

_MASKED_ROW_SOFTMAX_LAUNCH = r"""
const auto broadcast_shape = [](Var* input) {
    int dims[4] = {1, 1, 1, 1};
    const int rank = input->shape.size();
    for (int i = 0; i < rank; ++i) dims[4 - rank + i] = input->shape[i];
    return make_int4(dims[0], dims[1], dims[2], dims[3]);
};
long long mask_strides[4] = {};
for (int i = 0; i < in1->shape.size(); ++i)
    mask_strides[4 - in1->shape.size() + i] = in1->shape[i] == 1 ? 0 : in1->storage_stride(i);
masked_row_softmax<@expand(Project)><<<@expand(Grid), 128, in0_shape3 * sizeof(float)>>>(
    in0_p, in1_p, in2_p, out0_p, in0_shape1, in0_shape2, in0_shape3,
    make_longlong4(mask_strides[0], mask_strides[1], mask_strides[2], mask_strides[3]),
    broadcast_shape(in2), data.at("scale"), data.at("fill"), bool(data.at("invert_mask")),
    @expand(Value), @expand(ValueStrides), @expand(Columns));
CHECK(0 == cudaGetLastError());
"""


def _masked_row_source(project):
    replacements = {
        "Project": "true" if project else "false",
        "Grid": ("dim3(in0->num / in0_shape3, (in3_shape3 + 31) / 32)"
                 if project else "in0->num / in0_shape3"),
        "Value": "in3_p" if project else "nullptr",
        "ValueStrides": ("make_longlong4(in3->storage_stride(0), in3->storage_stride(1), "
                         "in3->storage_stride(2), 1)" if project else "longlong4{}"),
        "Columns": "in3_shape3" if project else "0",
    }
    code = _MASKED_ROW_SOFTMAX_LAUNCH
    for name, replacement in replacements.items():
        code = code.replace(f"@expand({name})", replacement)
    return code


if hasattr(jt.core, "_bind_masked_row_softmax"):
    jt.core._bind_masked_row_softmax(
        _MASKED_ROW_SOFTMAX_HEADER, _masked_row_source(False), _masked_row_source(True))


def _supports_softmax(a, log=False, zero_all_neg_inf=False, dim=-1):
    shape = a.shape
    ndim = len(shape)
    if ndim == 0:
        return False
    norm_dim = dim + ndim if dim < 0 else dim
    if norm_dim < 0 or norm_dim >= ndim:
        return False
    axis_len = int(shape[norm_dim])
    if axis_len <= 0:
        return False
    if norm_dim == ndim - 1:
        return True
    return axis_len <= 4096 and int(a.numel()) <= 2147483647


def can_softmax_v1(a, dim):
    return select_kernel("nn.softmax", a, dim=dim) is not None


def _softmax_schedule(length):
    if length < 10000:
        return "register", (125 if length % 125 == 0 else 128)
    if length <= 16384:
        return "register", (500 if length % 500 == 0 else 512)
    if length <= 65536:
        return "register", (250 if length % 250 == 0 else 256)
    return "stream", 512


def _softmax_streaming_grad(x, grad_x, threads, log=False):
    return jt.code(
        x.shape,
        x.dtype,
        [x, grad_x],
        cuda_header=f'''
#include <{library_resource('cub', 'home')}cub/cub.cuh>
#include <type/fp16_compute.h>
''',
        cuda_src=f'''
__global__ void kernel(in0_type* x, in1_type* g, out0_type* dx, int64_t len) {{
    typedef cub::BlockReduce<float, {threads}> BlockReduce;
    constexpr int need_log = {int(log)};
    __shared__ typename BlockReduce::TempStorage storage;
    __shared__ float row_sum;
    int64_t base = (int64_t)blockIdx.x * len;

    float local = 0.0f;
    for (int64_t col = threadIdx.x; col < len; col += blockDim.x)
        local += need_log
            ? float(g[base + col])
            : float(x[base + col]) * float(g[base + col]);
    float reduced = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) row_sum = reduced;
    __syncthreads();

    for (int64_t col = threadIdx.x; col < len; col += blockDim.x) {{
        float xv = float(x[base + col]);
        float gv = float(g[base + col]);
        dx[base + col] = need_log
            ? out0_type(gv - expf(xv) * row_sum)
            : out0_type(xv * (gv - row_sum));
    }}
}}
int64_t len = in0->shape[in0->shape.size()-1];
int64_t rows = in0->numel() / len;
kernel<<<(unsigned)rows, {threads}>>>(in0_p, in1_p, out0_p, len);
CHECK(0 == cudaGetLastError());
''')


@lru_cache(maxsize=8)
def _softmax_header(cub_home):
    return f'''
#include <{cub_home}cub/cub.cuh>
#include <type/fp16_compute.h>
#include <type_traits>
'''


def _softmax_v1_cls(length, log=False, zero_all_neg_inf=False):
    # Compile all attention schedules together. Crossing a warp, vector or
    # block boundary must not cost another nvcc invocation during decoding.
    if length <= 1024:
        return _register_softmax_cls(0, 0, 0, log, zero_all_neg_inf)
    # Keep wide register kernels separate to bound compiler time and spills.
    _, threads = _softmax_schedule(length)
    ilp = next((n for n in (8, 4, 2) if length % (threads * n) == 0), 1)
    groups = (length - 1) // (threads * ilp) + 1
    capacity = 1 << (groups - 1).bit_length()
    return _register_softmax_cls(threads, capacity, ilp, log, zero_all_neg_inf)


def _block_launch(threads, capacity, ilp, args, extra=""):
    def launch(t, n, v):
        return f"kernel<{t}, {n}, {v}{extra}><<<bnum, {t}>>>({args});"

    if threads:
        return launch(threads, capacity, ilp)
    # Preserve the previous CUB reduction tree and vector order, including
    # the 125-thread schedule for decimal widths. Vector loads cover whole
    # rows only. The scalar kernels guard the final partial block.
    def short(t):
        # Dispatch inside the compiled module. Only the last scalar group
        # can be partial, so nvcc can drop all other bounds checks.
        cases = []
        for groups in range(1, 9):
            vector = groups & -groups
            if vector > 1:
                cases.append(f"if (len == {groups * t}) {launch(t, groups // vector, vector)}")
            if t == 128 or vector == 1:
                cases.append(f"if (len <= {groups * t}) {launch(t, groups, 1)}")
        return " else ".join(cases)

    return f"if (len % 125 == 0) {{ {short(125)} }} else {{ {short(128)} }}"


@lru_cache(maxsize=256)
def _register_softmax_cls(threads, capacity, ilp, log, zero_all_neg_inf):
    bound = "(i * tnum + threadIdx.x) * ILP < len"
    if not threads:
        bound = "ILP > 1 || tnum == 125 || i + 1 < per_thread || " + bound
    for_loop = f"""
    #pragma unroll
    for (int i = 0; i < per_thread; ++i)
        if ({bound})
    """

    # Short rows need no communication between warps. Pack eight independent
    # warp reductions into one block when there are enough rows to fill
    # the GPU. Wider rows keep the block kernel: its extra
    # memory parallelism is faster once a warp holds too many columns.
    warp_source = f"""
template<int per>
__global__ void softmax_warp_rows(in0_type* x, out0_type* y, int len, int rows) {{
    long long row = static_cast<long long>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    constexpr int need_log = {int(log)};
    constexpr int zero_neg_inf = {int(zero_all_neg_inf)};
    float values[per];
    float maximum = -INFINITY;
    #pragma unroll
    for (int i = 0; i < per; ++i) {{
        int col = lane + i * 32;
        values[i] = col < len ? float(x[row * len + col]) : -INFINITY;
        maximum = ::max(maximum, values[i]);
    }}
    for (int offset = 16; offset > 0; offset >>= 1)
        maximum = ::max(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < per; ++i) {{
        if (lane + i * 32 < len) {{
            if (zero_neg_inf && !need_log && maximum == -INFINITY) {{
                values[i] = 0.0f;
            }} else if (need_log) {{
                values[i] -= maximum;
                total += expf(values[i]);
            }} else {{
                values[i] = expf(values[i] - maximum);
                total += values[i];
            }}
        }}
    }}
    for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    #pragma unroll
    for (int i = 0; i < per; ++i) {{
        int col = lane + i * 32;
        if (col < len) {{
            float value = (zero_neg_inf && !need_log && maximum == -INFINITY) ? 0.0f :
                (need_log ? values[i] - logf(total) : values[i] / total);
            y[row * len + col] = value;
        }}
    }}
}}
""" if not threads else ""
    launch = _block_launch(threads, capacity, ilp, "in0_p, out0_p, len, @Factor@", ", @Scale@")
    if warp_source:
        launch = f"""
const bool narrow_half_rows = sizeof(in0_type) == 2 && len <= 128;
if (len <= 256 && bnum >= (narrow_half_rows ? 1024 : 4096)
        && (narrow_half_rows || std::is_same<in0_type, float>::value)) {{
    const unsigned blocks = (static_cast<unsigned>(bnum) + 7) / 8;
    if (len <= 32) softmax_warp_rows<1><<<blocks, 256>>>(in0_p, out0_p, len, bnum);
    else if (len <= 64) softmax_warp_rows<2><<<blocks, 256>>>(in0_p, out0_p, len, bnum);
    else if (len <= 128) softmax_warp_rows<4><<<blocks, 256>>>(in0_p, out0_p, len, bnum);
    else softmax_warp_rows<8><<<blocks, 256>>>(in0_p, out0_p, len, bnum);
}} else {{
    {launch}
}}
"""

    execute_header = warp_source + f"""
template<int tnum, int per_thread, int ILP, bool scale_input>
__global__ void kernel(in0_type* x, out0_type* y, int len, float scale) {{
    typedef cub::BlockReduce<float, tnum> BlockReduce;
    constexpr int need_log = {int(log)};
    constexpr int zero_neg_inf = {int(zero_all_neg_inf)};
    __shared__ typename BlockReduce::TempStorage temp_storage;

    int64_t id = int64_t(blockIdx.x) * len;
    in0_type v[per_thread][ILP];
    {for_loop}
        vload<sizeof(in0_type)*ILP>(v[i], &x[id+(i*tnum+threadIdx.x)*ILP]);
    float v1 = -INFINITY;
    {for_loop}
        #pragma unroll
        for (int j=0; j<ILP; j++) {{
            if (scale_input) v[i][j] = float(v[i][j]) * scale;
            v1 = ::max(v1, float(v[i][j]));
        }}
    __shared__ float vmax;
#if CUB_VERSION >= 300000
    auto tmp = BlockReduce(temp_storage).Reduce(v1, ::cuda::maximum<>());
#else
    auto tmp = BlockReduce(temp_storage).Reduce(v1, cub::Max());
#endif
    if (threadIdx.x == 0)
        vmax = tmp;
    __syncthreads();

    v1 = 0;
    {for_loop}
        #pragma unroll
        for (int j=0; j<ILP; j++) {{
            if (zero_neg_inf && !need_log && vmax == -INFINITY) {{
                v[i][j] = 0.0f;
            }} else if (need_log) {{
                v[i][j] = float(v[i][j]) - vmax;
                v1 += expf(float(v[i][j]));
            }} else {{
                v[i][j] = expf(float(v[i][j]) - vmax);
                v1 += float(v[i][j]);
            }}
        }}

    tmp = BlockReduce(temp_storage).Sum(v1);
    __shared__ float vsum;
    if (threadIdx.x == 0)
        vsum = tmp;
    __syncthreads();

    {for_loop}
        #pragma unroll
        for (int j=0; j<ILP; j++) {{
            if (zero_neg_inf && !need_log && vmax == -INFINITY)
                v[i][j] = 0.0f;
            else if (need_log)
                v[i][j] = v[i][j] - @expand_op(log,@in0_type,vsum);
            else
                v[i][j] = float(v[i][j])/vsum;
        }}
    {for_loop}
        vload<sizeof(in0_type)*ILP>(&y[id+(i*tnum+threadIdx.x)*ILP], v[i]);
}}
"""
    execute_source = f"""
int len = in0->shape[in0->shape.size()-1];
int bnum = in0->numel() / len;
cudaGetLastError();
{launch}
CHECK(0 == cudaGetLastError());
"""
    grad_header = f"""
template<int tnum, int per_thread, int ILP>
__global__ void kernel(in0_type* x, in1_type* y, out0_type* z, int len) {{
    int64_t id = int64_t(blockIdx.x) * len;
    in0_type vx[per_thread][ILP];
    in0_type vy[per_thread][ILP];
    {for_loop} {{
        vload<sizeof(in0_type)*ILP>(vx[i], &x[id+(i*tnum+threadIdx.x)*ILP]);
        vload<sizeof(in0_type)*ILP>(vy[i], &y[id+(i*tnum+threadIdx.x)*ILP]);
    }}
    float v1 = 0;
    {for_loop} 
        #pragma unroll
        for (int j=0; j<ILP; j++)
            v1 += {"float(vy[i][j]);" if log else "float(vx[i][j]) * float(vy[i][j]);"}

    typedef cub::BlockReduce<float, tnum> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    auto tmp = BlockReduce(temp_storage).Sum(v1);
    __shared__ float reduce_var;
    if (threadIdx.x == 0)
        reduce_var = tmp;
    __syncthreads();

    {for_loop}
        #pragma unroll
        for (int j=0; j<ILP; j++)
            vx[i][j] = {
                "in0_type(float(vy[i][j]) - expf(float(vx[i][j])) * reduce_var);" if log 
                else "in0_type(float(vx[i][j]) * (float(vy[i][j]) - reduce_var));"
            }

    {for_loop}
        vload<sizeof(in0_type)*ILP>(&z[id+(i*tnum+threadIdx.x)*ILP],
            vx[i]);
}}
"""
    grad_launch = _block_launch(threads, capacity, ilp, "in0_p, in1_p, out0_p, len")
    grad_source = f"""
int len = in0->shape[in0->shape.size()-1];
int bnum = in0->numel() / len;
cudaGetLastError();
{grad_launch}
CHECK(0 == cudaGetLastError());
"""

    ordinary_source = execute_source.replace("@Scale@", "false").replace("@Factor@", "1.f")
    # Long rows amortize the load/normalize kernel. Read a pending scaled
    # product in place so the full scaled logits matrix needs no allocation.
    scaled_source = (execute_source.replace("@Scale@", "true").replace("@Factor@", 'data.at("scale")')
                     if not log and not zero_all_neg_inf else None)

    @lru_cache(maxsize=2)
    def kernel_header(cub_home, backward):
        code = grad_header if backward else execute_header
        return _softmax_header(cub_home) + "namespace jittor {\n" + code + "}\n"

    def forward(x, inference):
        header = kernel_header(library_resource("cub", "home"), False)
        if inference:
            return jt.core._cuda_inference_unary_code(
                x, ordinary_source, header, not log and not zero_all_neg_inf,
                scaled_source if x.shape[-1] > 256 else None)
        return jt.code(x.shape, x.dtype, [x], cuda_header=header, cuda_src=ordinary_source)

    class CodeSoftmax(jt.Function):
        def __init__(self, fused_rel_spec=None):
            super().__init__()
            self._fused_rel_spec = fused_rel_spec

        @staticmethod
        def inference(x):
            return forward(x, True)

        def execute(self, *args):
            if self._fused_rel_spec is not None:
                from jittor.backends.cuda.kernels.indexing.gather_cuda import (
                    run_fused_2bmm_gather_masked_softmax_fwd,
                )
                out = run_fused_2bmm_gather_masked_softmax_fwd(self._fused_rel_spec, args)
                # Do NOT save args[0] (logical masked_logits) so it stays unmaterialized
                # on the fused forward path; Tapes preserves its backward edge.
                self.save_vars = (out,) + args[1:]
                return out
            x = args[0]
            self.save_vars = forward(x, False)
            return self.save_vars

        def grad(self, grad_x):
            if self._fused_rel_spec is not None:
                from jittor.backends.cuda.kernels.indexing.gather_cuda import (
                    run_fused_2bmm_gather_masked_softmax_bwd,
                )
                out = self.save_vars[0]
                saved_args = self.save_vars[1:]
                return run_fused_2bmm_gather_masked_softmax_bwd(
                    self._fused_rel_spec, out, grad_x, saved_args
                )
            x = self.save_vars
            # Non-vectorized register kernels above roughly 48K columns spill
            # heavily in backward (for example, 255 registers at 65535). Keep
            # their faster register-resident forward, but use the bounded
            # streaming reduction for backward. Aligned ILP paths such as
            # 65536 remain faster with the register kernel.
            # The streaming kernel loads the saved output and cotangent
            # using their own types. The vectorized loads assume one type.
            if grad_x.dtype != x.dtype or (x.shape[-1] > 49152 and ilp == 1):
                return _softmax_streaming_grad(x, grad_x, 512, log)
            return jt.code(x.shape, x.dtype, [x, grad_x],
                           cuda_header=kernel_header(library_resource("cub", "home"), True),
                           cuda_src=grad_source)
    return CodeSoftmax


# Wide contiguous FP32 log-softmax follows the CUDA reduction order used by
# ATen: float4 chunks, a scalar tail, then down-shuffles across lanes and warps.
_WIDE_FP32_LOG = r"""
__global__ void wide_log_softmax(const float* x, float* y, int width) {
    __shared__ float partial[32];
    __shared__ float maximum;
    __shared__ float log_sum;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;
    x += int64_t(blockIdx.x) * width;
    y += int64_t(blockIdx.x) * width;
    float high = -INFINITY;
    for (int j = tid; j < width; j += blockDim.x) high = fmaxf(high, x[j]);
    for (int d = 16; d; d >>= 1)
        high = fmaxf(high, __shfl_down_sync(0xffffffff, high, d));
    if (lane == 0) partial[warp] = high;
    __syncthreads();
    if (warp == 0) {
        high = partial[lane];
        for (int d = 16; d; d >>= 1)
            high = fmaxf(high, __shfl_down_sync(0xffffffff, high, d));
        if (lane == 0) maximum = high;
    }
    __syncthreads();
    const int shift = (uintptr_t(x) % 16) / sizeof(float);
    const int prefix = shift ? blockDim.x - shift : 0;
    float sum = 0.f;
    if (shift && tid >= shift) sum = expf(x[tid - shift] - maximum);
    int end = width - (width - prefix) % (4 * blockDim.x);
    for (int j = prefix + 4 * tid; j < end; j += 4 * blockDim.x) {
        float4 v = *reinterpret_cast<const float4*>(x + j);
        sum += expf(v.x - maximum);
        sum += expf(v.y - maximum);
        sum += expf(v.z - maximum);
        sum += expf(v.w - maximum);
    }
    for (int j = end + tid; j < width; j += blockDim.x) sum += expf(x[j] - maximum);
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = partial[lane];
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
        if (lane == 0) log_sum = logf(sum);
    }
    __syncthreads();
    for (int j = tid; j < width; j += blockDim.x) y[j] = (x[j] - maximum) - log_sum;
}
int width = in0->shape[in0->shape.size()-1];
int rows = in0->num / width;
if (rows) wide_log_softmax<<<rows, 1024>>>(in0_p, out0_p, width);
CHECK(0 == cudaGetLastError());
"""


_ROW_FLOOR_INPUT = r"""
__device__ __forceinline__ static float softmax_floor_input(float value, float floor) {
    return value < floor ? -CUDART_INF_F : value;
}
"""


# Large vocabularies with only a few rows underutilize a one-block-per-row
# reduction. Compute per-tile maxima and sums, then scale independent tiles.
_TILED_FP32_SOFTMAX = r"""
__global__ static void tiled_softmax_stats(const float* input, float* stats, int width, int tiles) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float maximum;
    const int row = blockIdx.y;
    const int start = blockIdx.x * 4096;
    const int end = min(start + 4096, width);
    const int row_base = row * width;
    float partial_max = -CUDART_INF_F;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x)
        partial_max = fmaxf(partial_max, input[row_base + i]);
    #if CUB_VERSION >= 300000
    const float reduced_max = Reduce(scratch).Reduce(partial_max, cuda::maximum<>{});
    #else
    const float reduced_max = Reduce(scratch).Reduce(partial_max, cub::Max());
    #endif
    if (threadIdx.x == 0) maximum = reduced_max;
    __syncthreads();
    float partial_sum = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        const float value = input[row_base + i];
        // A fully masked tile contributes zero; a NaN still propagates.
        partial_sum += (maximum == -CUDART_INF_F && value == maximum) ? 0.0f : expf(value - maximum);
    }
    const float reduced_sum = Reduce(scratch).Sum(partial_sum);
    if (threadIdx.x == 0) {
        int index = 2 * (row * tiles + blockIdx.x);
        stats[index] = maximum;
        stats[index + 1] = reduced_sum;
    }
}
__global__ static void tiled_softmax_out(const float* input, const float* stats, float* output,
                                         int width, int tiles) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float maximum, total;
    const int row = blockIdx.y;
    const int base = 2 * row * tiles;
    const int start = blockIdx.x * 4096;
    const int end = min(start + 4096, width);
    float partial_max = -CUDART_INF_F;
    for (int i = threadIdx.x; i < tiles; i += blockDim.x)
        partial_max = fmaxf(partial_max, stats[base + 2*i]);
    #if CUB_VERSION >= 300000
    const float reduced_max = Reduce(scratch).Reduce(partial_max, cuda::maximum<>{});
    #else
    const float reduced_max = Reduce(scratch).Reduce(partial_max, cub::Max());
    #endif
    if (threadIdx.x == 0) maximum = reduced_max;
    __syncthreads();
    float partial_sum = 0.0f;
    for (int i = threadIdx.x; i < tiles; i += blockDim.x) {
        const float tile_max = stats[base + 2*i];
        const float tile_sum = stats[base + 2*i + 1];
        partial_sum += tile_max == -CUDART_INF_F ? tile_sum : tile_sum * expf(tile_max - maximum);
    }
    const float reduced_sum = Reduce(scratch).Sum(partial_sum);
    if (threadIdx.x == 0) total = reduced_sum;
    __syncthreads();
    const float reciprocal = 1.0f / total;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        const int index = row * width + i;
        output[index] = expf(input[index] - maximum) * reciprocal;
    }
}
const int width = in0_shape1;
const int tiles = (width + 4095) / 4096;
auto stream = reinterpret_cast<cudaStream_t>(
    backend_stream({BackendId::Cuda, current_device()}, BackendStreamKind::Compute).handle);
tiled_softmax_stats<<<dim3(tiles, in0_shape0), 256, 0, stream>>>(in0_p, out1_p, width, tiles);
tiled_softmax_out<<<dim3(tiles, in0_shape0), 256, 0, stream>>>(in0_p, out1_p, out0_p, width, tiles);
CHECK(cudaGetLastError() == cudaSuccess);
"""


@lru_cache(maxsize=2)
def _wide_tiled_softmax_source(masked):
    if not masked:
        return _TILED_FP32_SOFTMAX
    source = _TILED_FP32_SOFTMAX.replace("const float* input, ", "const float* input, const float* floors, ")
    source = source.replace("    const int row = blockIdx.y;",
                            "    const int row = blockIdx.y;\n    const float floor = floors[row];")
    source = source.replace("input[row_base + i]", "softmax_floor_input(input[row_base + i], floor)")
    source = source.replace("input[index]", "softmax_floor_input(input[index], floor)")
    source = source.replace("(in0_p, out1_p,", "(in0_p, in1_p, out1_p,")
    return source


def _wide_tiled_softmax(rows, floors=None):
    count, width = rows.shape
    tiles = (width + 4095) // 4096
    masked = floors is not None
    output, _ = jt.code(
        [rows.shape, (count, 2 * tiles)], [rows.dtype, rows.dtype],
        [rows, floors] if masked else [rows],
        cuda_header=f'''
#include <{library_resource('cub', 'home')}cub/cub.cuh>
#include <math_constants.h>
#include "runtime/device.h"
''' + (_ROW_FLOOR_INPUT if masked else ""),
        cuda_src=_wide_tiled_softmax_source(masked), backend="cuda")
    return output


@lru_cache(maxsize=8)
def _softmax_streaming_cls(threads, log=False, zero_all_neg_inf=False):
    # Large vocabularies cannot keep a complete row in registers without
    # spilling or exceeding the per-block register limit. Re-read logits for
    # max, exp-sum and output instead; this remains one launch and bounds
    # register use independently of vocabulary size.
    execute_source = f'''
__global__ void kernel(in0_type* x, out0_type* y, int64_t len) {{
    typedef cub::BlockReduce<float, {threads}> BlockReduce;
    constexpr int need_log = {int(log)};
    constexpr int zero_neg_inf = {int(zero_all_neg_inf)};
    __shared__ typename BlockReduce::TempStorage storage;
    __shared__ float row_max;
    __shared__ float row_sum;
    int64_t base = (int64_t)blockIdx.x * len;

    float local = -INFINITY;
    for (int64_t col = threadIdx.x; col < len; col += blockDim.x)
        local = ::max(local, float(x[base + col]));
#if CUB_VERSION >= 300000
    float reduced = BlockReduce(storage).Reduce(local, ::cuda::maximum<>());
#else
    float reduced = BlockReduce(storage).Reduce(local, cub::Max());
#endif
    if (threadIdx.x == 0) row_max = reduced;
    __syncthreads();

    local = 0.0f;
    for (int64_t col = threadIdx.x; col < len; col += blockDim.x)
        local += (zero_neg_inf && !need_log && row_max == -INFINITY)
            ? 0.0f : expf(float(x[base + col]) - row_max);
    reduced = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) row_sum = reduced;
    __syncthreads();

    for (int64_t col = threadIdx.x; col < len; col += blockDim.x) {{
        float shifted = float(x[base + col]) - row_max;
        y[base + col] = (zero_neg_inf && !need_log && row_max == -INFINITY)
            ? out0_type(0.0f) : need_log
            ? out0_type(shifted - logf(row_sum))
            : out0_type(expf(shifted) / row_sum);
    }}
}}
int64_t len = in0->shape[in0->shape.size()-1];
int64_t rows = in0->numel() / len;
kernel<<<(unsigned)rows, {threads}>>>(in0_p, out0_p, len);
CHECK(0 == cudaGetLastError());
'''

    class CodeSoftmaxStreaming(jt.Function):
        def execute(self, x):
            if (not log and not zero_all_neg_inf and str(x.dtype) in ("float32", "torch.float32")
                    and x.ndim == 2 and 0 < x.shape[0] <= 8 and x.shape[1] <= 262144
                    and x._storage_is_contiguous()):
                self.save_vars = _wide_tiled_softmax(x)
                return self.save_vars
            self.save_vars = jt.code(
                x.shape,
                x.dtype,
                [x],
                cuda_header=f'''
#include <{library_resource('cub', 'home')}cub/cub.cuh>
#include <type/fp16_compute.h>
''',
                cuda_src=(_WIDE_FP32_LOG if log and str(x.dtype) in ("float32", "torch.float32")
                          else execute_source))
            return self.save_vars

        def grad(self, grad_x):
            x = self.save_vars
            return _softmax_streaming_grad(x, grad_x, threads, log)
    return CodeSoftmaxStreaming


def _softmax_fp32_with_row_floor(rows, floors):
    """Apply a row floor before ordinary FP32 softmax, without a masked copy."""
    if (not jt.flags.use_cuda or not jt.flags.no_grad
            or rows.ndim != 2 or not 0 < rows.shape[0] <= 8
            or not 65536 < rows.shape[1] <= 262144
            or tuple(floors.shape) != (rows.shape[0], 1)
            or str(rows.dtype) not in ("float32", "torch.float32")
            or rows.dtype != floors.dtype
            or rows.placement_backend != 1 or floors.placement_backend != 1
            or rows.device_id != floors.device_id
            or not rows._storage_is_contiguous() or not floors._storage_is_contiguous()):
        return None
    return _wide_tiled_softmax(rows, floors)


def _softmax_strided_grad(y, grad_y, norm_dim, log=False):
    return jt.code(
        y.shape,
        y.dtype,
        [y, grad_y],
        data={"dim": int(norm_dim)},
        cuda_header='#include <type/fp16_compute.h>\n',
        cuda_src=f'''
__global__ void softmax_strided_bwd(
    const in0_type* __restrict__ y, const in1_type* __restrict__ g,
    out0_type* __restrict__ dx, long long outer, int K, long long inner
) {{
    constexpr int need_log = {int(log)};
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = outer * inner;
    if (idx >= total) return;
    long long o = idx / inner;
    long long c = idx - o * inner;
    long long base = o * (long long)K * inner + c;
    float dot = 0.0f;
    for (int k = 0; k < K; ++k) {{
        long long off = base + (long long)k * inner;
        dot += need_log ? float(g[off]) : float(y[off]) * float(g[off]);
    }}
    for (int k = 0; k < K; ++k) {{
        long long off = base + (long long)k * inner;
        float yv = float(y[off]);
        float gv = float(g[off]);
        dx[off] = need_log ? out0_type(gv - expf(yv) * dot) : out0_type(yv * (gv - dot));
    }}
}}
int d = (int)data.at("dim");
int nd = (int)in0->shape.size();
long long outer = 1, inner = 1;
for (int i = 0; i < d; ++i) outer *= in0->shape[i];
for (int i = d + 1; i < nd; ++i) inner *= in0->shape[i];
int K = (int)in0->shape[d];
long long total = outer * inner;
if (total > 0) {{
    int blocks = (int)((total + 255) / 256);
    softmax_strided_bwd<<<blocks, 256>>>(in0_p, in1_p, out0_p, outer, K, inner);
    CHECK(0 == cudaGetLastError());
}}
''')


@lru_cache(maxsize=128)
def _softmax_strided_cls(reg_k, log=False, zero_all_neg_inf=False):
    if reg_k > 0:
        execute_source = f'''
__global__ void softmax_strided_reg(
    const in0_type* __restrict__ x, out0_type* __restrict__ y,
    long long outer, long long inner, float mul_scale
) {{
    constexpr int K = {reg_k};
    constexpr int need_log = {int(log)};
    constexpr int zero_neg_inf = {int(zero_all_neg_inf)};
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = outer * inner;
    if (idx >= total) return;
    long long o = idx / inner;
    long long c = idx - o * inner;
    long long base = o * (long long)K * inner + c;
    float vals[K];
    float vmax = -INFINITY;
    bool has_nan = false;
    #pragma unroll
    for (int k = 0; k < K; ++k) {{
        float v = float(x[base + (long long)k * inner]) * mul_scale;
        vals[k] = v;
        if (isnan(v)) has_nan = true;
        vmax = fmaxf(vmax, v);
    }}
    if (zero_neg_inf && !need_log && !has_nan && vmax == -INFINITY) {{
        #pragma unroll
        for (int k = 0; k < K; ++k) y[base + (long long)k * inner] = out0_type(0.0f);
        return;
    }}
    if (has_nan) vmax = NAN;
    float vsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; ++k) {{
        if (need_log) {{
            vals[k] -= vmax;
            vsum += expf(vals[k]);
        }} else {{
            float e = expf(vals[k] - vmax);
            vals[k] = e;
            vsum += e;
        }}
    }}
    float scale = need_log ? logf(vsum) : (1.0f / vsum);
    #pragma unroll
    for (int k = 0; k < K; ++k) {{
        y[base + (long long)k * inner] = out0_type(need_log ? (vals[k] - scale) : (vals[k] * scale));
    }}
}}
int d = (int)data.at("dim");
float mul_scale = (float)data.at("scale");
int nd = (int)in0->shape.size();
long long outer = 1, inner = 1;
for (int i = 0; i < d; ++i) outer *= in0->shape[i];
for (int i = d + 1; i < nd; ++i) inner *= in0->shape[i];
long long total = outer * inner;
if (total > 0) {{
    int blocks = (int)((total + 255) / 256);
    softmax_strided_reg<<<blocks, 256>>>(in0_p, out0_p, outer, inner, mul_scale);
    CHECK(0 == cudaGetLastError());
}}
'''
    else:
        execute_source = f'''
__global__ void softmax_strided_stream(
    const in0_type* __restrict__ x, out0_type* __restrict__ y,
    long long outer, int K, long long inner, float mul_scale
) {{
    constexpr int need_log = {int(log)};
    constexpr int zero_neg_inf = {int(zero_all_neg_inf)};
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = outer * inner;
    if (idx >= total) return;
    long long o = idx / inner;
    long long c = idx - o * inner;
    long long base = o * (long long)K * inner + c;
    float vmax = -INFINITY;
    bool has_nan = false;
    for (int k = 0; k < K; ++k) {{
        float v = float(x[base + (long long)k * inner]) * mul_scale;
        if (isnan(v)) has_nan = true;
        vmax = fmaxf(vmax, v);
    }}
    if (zero_neg_inf && !need_log && !has_nan && vmax == -INFINITY) {{
        for (int k = 0; k < K; ++k) y[base + (long long)k * inner] = out0_type(0.0f);
        return;
    }}
    if (has_nan) vmax = NAN;
    float vsum = 0.0f;
    for (int k = 0; k < K; ++k) {{
        vsum += expf(float(x[base + (long long)k * inner]) * mul_scale - vmax);
    }}
    float scale = need_log ? logf(vsum) : (1.0f / vsum);
    for (int k = 0; k < K; ++k) {{
        long long off = base + (long long)k * inner;
        float shifted = float(x[off]) * mul_scale - vmax;
        y[off] = out0_type(need_log ? (shifted - scale) : (expf(shifted) * scale));
    }}
}}
int d = (int)data.at("dim");
float mul_scale = (float)data.at("scale");
int nd = (int)in0->shape.size();
long long outer = 1, inner = 1;
for (int i = 0; i < d; ++i) outer *= in0->shape[i];
for (int i = d + 1; i < nd; ++i) inner *= in0->shape[i];
int K = (int)in0->shape[d];
long long total = outer * inner;
if (total > 0) {{
    int blocks = (int)((total + 255) / 256);
    softmax_strided_stream<<<blocks, 256>>>(in0_p, out0_p, outer, K, inner, mul_scale);
    CHECK(0 == cudaGetLastError());
}}
'''

    class CodeSoftmaxStrided(jt.Function):
        @staticmethod
        def inference(x, norm_dim, mul_scale=1.0):
            return jt.code(
                x.shape, x.dtype, [x],
                data={"dim": int(norm_dim), "scale": float(mul_scale)},
                cuda_header='#include <type/fp16_compute.h>\n',
                cuda_src=execute_source)

        def _run_call(self, *inputs):
            self._saved_input = jt.ops.reshape(inputs[0], inputs[0].shape)
            return super()._run_call(*inputs)

        def execute(self, x, norm_dim):
            self._dim = int(norm_dim)
            self.save_vars = jt.code(
                x.shape, x.dtype, [x],
                data={"dim": self._dim, "scale": 1.0},
                cuda_header='#include <type/fp16_compute.h>\n',
                cuda_src=execute_source)
            return self.save_vars

        def grad(self, grad_x):
            if not requested_by_torch_autograd():
                return _softmax_strided_grad(self.save_vars, grad_x, self._dim, bool(log))
            x = self._saved_input
            shifted = x - jt.max(x, self._dim, keepdims=True)
            if log:
                y = shifted - jt.log(jt.exp(shifted).sum(self._dim, keepdims=True))
                return grad_x - jt.exp(y) * grad_x.sum(self._dim, keepdims=True)
            y = jt.exp(shifted)
            y = y / y.sum(self._dim, keepdims=True)
            dot = (y * grad_x).sum(self._dim, keepdims=True)
            return y * (grad_x - dot)

    return CodeSoftmaxStrided


def _unwrap_pending_scalar_scale(a):
    """Unwrap pending ``src * scalar`` or ``src / scalar`` for inference softmax."""
    if not jt.flags.no_grad or a.is_finished:
        return a, 1.0
    op = a._producer_op()
    if op not in ("binary.multiply", "binary.divide"):
        return a, 1.0
    ins = a._inputs()
    if len(ins) != 2:
        return a, 1.0
    lhs, rhs = ins

    reader = getattr(jt.core, "_pending_host_scalar", None)
    if reader is None:
        return a, 1.0
    scalar = reader(rhs)
    src = lhs
    if scalar is None and op == "binary.multiply":
        scalar = reader(lhs)
        src = rhs
    if scalar is None:
        return a, 1.0
    if op == "binary.divide":
        if scalar == 0.0:
            return a, 1.0
        scale = 1.0 / scalar
    else:
        scale = scalar
    if (tuple(src.shape) != tuple(a.shape) or src.dtype != a.dtype
            or not src._storage_is_contiguous()):
        return a, 1.0
    return src, float(scale)


@optional_kernel("nn.softmax", "cuda", dtypes=("float16", "bfloat16", "float32"),
                 supports=_supports_softmax)
def _softmax_v1(a, log=False, zero_all_neg_inf=False, dim=-1):
    ndim = len(a.shape)
    norm_dim = dim + ndim if dim < 0 else dim
    if norm_dim != ndim - 1:
        inner = 1
        for s in a.shape[norm_dim + 1:]:
            inner *= int(s)
        if inner == 0:
            return a + 0
        if inner > 1:
            axis_len = int(a.shape[norm_dim])
            cls = _softmax_strided_cls(
                axis_len if axis_len <= 32 else 0,
                bool(log),
                bool(zero_all_neg_inf),
            )
            if jt.flags.no_grad:
                src, mul_scale = _unwrap_pending_scalar_scale(a)
                res = cls.inference(src, norm_dim, mul_scale)
                if (not log and not zero_all_neg_inf and axis_len <= 32
                        and src.placement_backend == 1 and src._storage_is_contiguous()):
                    _record_strided_softmax(res, src, norm_dim, mul_scale)
                return res
            return cls()(a, norm_dim)
        # Trailing singleton dimensions: reshape so the softmax axis is last.
        flat = a.reshape(a.shape[:norm_dim + 1])
        return _softmax_v1(flat, log=log, zero_all_neg_inf=zero_all_neg_inf, dim=-1).reshape(a.shape)
    length = int(a.shape[-1])
    if (not log and not zero_all_neg_inf and ndim == 4
            and 16 <= length <= 2048 and not jt.flags.amp_reg
            and a.placement_backend == 1 and _dtype_name(a.dtype) == "float32"
            and not a.is_finished and a._producer_op() == "ternary"):
        if jt.flags.no_grad:
            from jittor.backends.cuda.kernels.indexing.gather_cuda import try_fused_masked_gather_softmax
            fused_masked = try_fused_masked_gather_softmax(a)
            if fused_masked is not None:
                return fused_masked
        elif length <= 512:
            from jittor.backends.cuda.kernels.indexing.gather_cuda import (
                match_fused_2bmm_gather_masked_softmax_train,
            )
            matched_rel = match_fused_2bmm_gather_masked_softmax_train(a)
            if matched_rel is not None:
                rel_spec, rel_args = matched_rel
                cls = _softmax_v1_cls(length, False, False)
                return cls(rel_spec)(*rel_args)
    # Only ordinary softmax zeroes fully masked rows. Log-softmax must
    # preserve NaNs even when the attention caller requests this option.
    if log:
        zero_all_neg_inf = False
    result = None
    if not zero_all_neg_inf and (length <= 65536 or _dtype_name(a.dtype) != "float32"):
        result = _BACKEND_SOFTMAX(a, -1, bool(log))
    no_grad = jt.flags.no_grad
    if result is None:
        # Masked rows, AMP/dynamic declines and wide FP32 vocabulary rows
        # (exact reduction order and row-floor fusion) still need CodeOps.
        kind, threads = _softmax_schedule(length)
        cls = (_softmax_v1_cls(length, bool(log), zero_all_neg_inf)
               if kind == "register" else
               _softmax_streaming_cls(threads, bool(log), zero_all_neg_inf))
        result = cls.inference(a) if kind == "register" and no_grad else cls()(a)
    if not zero_all_neg_inf and not result.is_finished and a.placement_backend == 1:
        if log and a._storage_is_contiguous():
            _record_pending_log_softmax(result, a)
        elif not log and length > 4096:
            _record_pending_softmax(result, a)
    if (not log and not zero_all_neg_inf and no_grad and a.ndim in (3, 4)
            and ((a.ndim == 4 and 16 <= length <= 64 and a.numel() // length >= 1024)
                 or length >= 128)):
        from .short_attention_cuda import record_softmax
        record_softmax(result, a)
    return result


def softmax_v1(a, log=False, zero_all_neg_inf=False):
    return _softmax_v1(a, log=log, zero_all_neg_inf=zero_all_neg_inf)


def _supports_torch_logsumexp(x):
    return (x.ndim == 2 and int(x.shape[0]) > 0 and int(x.shape[1]) > 0
            and x.numel() <= 2147483647 and x._storage_is_contiguous())


_ONLINE_LSE_F32_HEADER = r"""
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ void jt_lse_add1(float& m, float& s, int& flags, float v) {
    if (isnan(v)) { flags |= 1; return; }
    if (v == INFINITY) { flags |= 2; return; }
    if (v == -INFINITY) return;
    if (s == 0.0f) {
        m = v;
        s = 1.0f;
    } else if (v > m) {
        s = s * ::expf(m - v) + 1.0f;
        m = v;
    } else {
        s += ::expf(v - m);
    }
}

__device__ __forceinline__ void jt_lse_add4(
    float& m, float& s, int& flags, float v0, float v1, float v2, float v3
) {
    if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) {
        flags |= 1;
        return;
    }
    float lm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    if (lm == INFINITY) {
        flags |= 2;
        return;
    }
    if (lm > -INFINITY) {
        if (lm > m) {
            s = (s == 0.0f) ? 0.0f : (s * ::expf(m - lm));
            m = lm;
        }
        s += ::expf(v0 - m) + ::expf(v1 - m) + ::expf(v2 - m) + ::expf(v3 - m);
    }
}

__device__ __forceinline__ void jt_lse_merge(
    float& m, float& s, int& flags, float om, float os, int oflags
) {
    flags |= oflags;
    if (flags != 0 || os == 0.0f) return;
    if (s == 0.0f) {
        m = om;
        s = os;
        return;
    }
    if (m >= om) {
        s += os * ::expf(om - m);
    } else {
        s = os + s * ::expf(m - om);
        m = om;
    }
}

template <int THREADS>
__global__ __launch_bounds__(THREADS) static void jt_online_lse_f32_k(
    const float* __restrict__ x, float* __restrict__ y, int64_t rows, int64_t len
) {
    constexpr int NWARPS = THREADS >> 5;
    __shared__ float sm_m[NWARPS];
    __shared__ float sm_s[NWARPS];
    __shared__ int sm_f[NWARPS];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* rx = x + row * len;
        float m = -INFINITY;
        float s = 0.0f;
        int flags = 0;
        if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
            const int64_t c4 = len >> 2;
            const float4* rx4 = reinterpret_cast<const float4*>(rx);
            for (int64_t i = tid; i < c4; i += THREADS) {
                float4 v = rx4[i];
                jt_lse_add4(m, s, flags, v.x, v.y, v.z, v.w);
            }
            for (int64_t c = (c4 << 2) + tid; c < len; c += THREADS) {
                jt_lse_add1(m, s, flags, rx[c]);
            }
        } else {
            for (int64_t c = tid; c < len; c += THREADS) {
                jt_lse_add1(m, s, flags, rx[c]);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, d);
            float os = __shfl_down_sync(0xffffffffu, s, d);
            int of = __shfl_down_sync(0xffffffffu, flags, d);
            jt_lse_merge(m, s, flags, om, os, of);
        }
        if (lane == 0) {
            sm_m[wid] = m;
            sm_s[wid] = s;
            sm_f[wid] = flags;
        }
        __syncthreads();
        if (wid == 0) {
            m = (lane < NWARPS) ? sm_m[lane] : -INFINITY;
            s = (lane < NWARPS) ? sm_s[lane] : 0.0f;
            flags = (lane < NWARPS) ? sm_f[lane] : 0;
            #pragma unroll
            for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, m, d);
                float os = __shfl_down_sync(0xffffffffu, s, d);
                int of = __shfl_down_sync(0xffffffffu, flags, d);
                jt_lse_merge(m, s, flags, om, os, of);
            }
            if (lane == 0) {
                if (flags & 1) y[row] = nanf("");
                else if (flags & 2) y[row] = INFINITY;
                else if (s == 0.0f) y[row] = -INFINITY;
                else y[row] = m + ::logf(s);
            }
        }
        __syncthreads();
    }
}
"""


@optional_kernel("nn.torch_logsumexp_last", "cuda", dtypes=("float32",),
                 supports=_supports_torch_logsumexp)
def _torch_logsumexp_last(x):
    """Fixed-order 1-pass vectorized row LSE with Torch's NaN and infinity behavior.

    This opt-in kernel is selected by the Torch compatibility frontend only;
    it does not alter native Jittor reductions or the cross-entropy kernel.
    """
    return jt.code(
        (int(x.shape[0]),), x.dtype, [x],
        cuda_header=_ONLINE_LSE_F32_HEADER,
        cuda_src="""
const int64_t rows = in0->shape[0];
const int64_t len = in0->shape[1];
const int blocks = (int)std::min<int64_t>(rows, 65535);
if (blocks > 0 && len > 0) {
    jt_online_lse_f32_k<512><<<blocks, 512>>>(in0_p, out0_p, rows, len);
    CHECK(0 == cudaGetLastError());
}
""")


# ---------------------------------------------------------------------------
# Pending last-dim log_softmax / vocab softmax tracking & 1-pass online entropy
# ---------------------------------------------------------------------------

_PENDING_LOG_SOFTMAX = {}
_PENDING_LOG_SOFTMAX_MAX = 32

_PENDING_SOFTMAX = {}
_PENDING_SOFTMAX_BY_SRC = {}
_PENDING_SOFTMAX_MAX = 32

_PENDING_LSE_COMPANION = {}
_PENDING_LSE_COMPANION_MAX = 16


def _record_pending_log_softmax(out, src):
    if len(_PENDING_LOG_SOFTMAX) >= _PENDING_LOG_SOFTMAX_MAX:
        _PENDING_LOG_SOFTMAX.pop(next(iter(_PENDING_LOG_SOFTMAX)))
    try:
        src_ref = weakref.ref(src)
    except TypeError:
        src_ref = None
    lp_req_grad = (not jt.flags.no_grad) and (not out.is_stop_grad())
    _PENDING_LOG_SOFTMAX[out.var_ptr] = (
        out.id,
        out._producer_op(),
        out._saved_storage_version(),
        src.id,
        src._saved_storage_version(),
        src_ref,
        lp_req_grad,
    )


def lookup_pending_log_softmax_with_grad(var):
    """Return ``(src, lp_requires_grad)`` if ``var`` is a pending last-dim log_softmax."""
    if not _PENDING_LOG_SOFTMAX or not isinstance(var, jt.Var) or var.is_finished:
        return None, False
    entry = _PENDING_LOG_SOFTMAX.get(var.var_ptr)
    if entry is None:
        return None, False
    node_id, prod_op, ver, src_id, src_ver, src_ref, lp_req_grad = entry
    if (var.id != node_id
            or var._producer_op() != prod_op
            or var._saved_storage_version() != ver):
        return None, False
    ins = var._inputs()
    if len(ins) != 1 or ins[0].id != src_id:
        return None, False
    eff_req_grad = bool(lp_req_grad) and (not var.is_stop_grad())
    orig = src_ref() if src_ref is not None else None
    src = orig if (isinstance(orig, jt.Var) and orig.id == src_id) else ins[0]
    if (src._saved_storage_version() != src_ver
            or tuple(int(d) for d in src.shape) != tuple(int(d) for d in var.shape)):
        return None, False
    return src, eff_req_grad


def lookup_pending_log_softmax(var):
    """Return the unmaterialized source logits if ``var`` is a pending last-dim log_softmax."""
    src, _ = lookup_pending_log_softmax_with_grad(var)
    return src


def _record_pending_softmax(out, src):
    if len(_PENDING_SOFTMAX) >= _PENDING_SOFTMAX_MAX:
        _PENDING_SOFTMAX.pop(next(iter(_PENDING_SOFTMAX)))
    if len(_PENDING_SOFTMAX_BY_SRC) >= _PENDING_SOFTMAX_MAX:
        _PENDING_SOFTMAX_BY_SRC.pop(next(iter(_PENDING_SOFTMAX_BY_SRC)))
    try:
        src_ref = weakref.ref(src)
    except TypeError:
        src_ref = None
    try:
        out_ref = weakref.ref(out)
    except TypeError:
        out_ref = None
    sm_req_grad = (not jt.flags.no_grad) and (not out.is_stop_grad())
    src_ver = src._saved_storage_version()
    out_ptr = out.var_ptr
    _PENDING_SOFTMAX[out_ptr] = (
        out.id,
        out._producer_op(),
        out._saved_storage_version(),
        src.id,
        src_ver,
        src_ref,
        sm_req_grad,
    )
    _PENDING_SOFTMAX_BY_SRC[src.var_ptr] = (src.id, src_ver, out.id, out_ptr, out_ref)


def _has_live_pending_softmax_for_src(src):
    if not _PENDING_SOFTMAX_BY_SRC or not isinstance(src, jt.Var):
        return False
    entry = _PENDING_SOFTMAX_BY_SRC.get(src.var_ptr)
    if entry is None:
        return False
    src_id, src_ver, out_id, out_ptr, out_ref = entry
    if src.id != src_id or src._saved_storage_version() != src_ver:
        return False
    if out_ptr not in _PENDING_SOFTMAX:
        return False
    out = out_ref() if out_ref is not None else None
    if out is not None and (out.id != out_id or out.is_finished):
        return False
    return True


def _lookup_pending_softmax_with_grad(var):
    """Return ``(src, sm_requires_grad)`` if ``var`` is a pending vocab last-dim softmax."""
    if not _PENDING_SOFTMAX or not isinstance(var, jt.Var) or var.is_finished:
        return None, False
    entry = _PENDING_SOFTMAX.get(var.var_ptr)
    if entry is None:
        return None, False
    node_id, prod_op, ver, src_id, src_ver, src_ref, sm_req_grad = entry
    if (var.id != node_id
            or var._producer_op() != prod_op
            or var._saved_storage_version() != ver):
        return None, False
    ins = var._inputs()
    if len(ins) != 1 or ins[0].id != src_id:
        return None, False
    eff_req_grad = bool(sm_req_grad) and (not var.is_stop_grad())
    orig = src_ref() if src_ref is not None else None
    src = orig if (isinstance(orig, jt.Var) and orig.id == src_id) else ins[0]
    if (src._saved_storage_version() != src_ver
            or tuple(int(d) for d in src.shape) != tuple(int(d) for d in var.shape)):
        return None, False
    return src, eff_req_grad


_FUSED_ENTROPY_HEADER = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

template <int DTYPE>
__device__ __forceinline__ float jt_ent_load_f32(const void* p, int64_t idx) {
    if constexpr (DTYPE == 0) {
        return static_cast<const float*>(p)[idx];
    } else if constexpr (DTYPE == 1) {
        return __half2float(static_cast<const __half*>(p)[idx]);
    } else {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[idx]);
    }
}

template <int DTYPE>
__device__ __forceinline__ void jt_ent_store_f32(void* p, int64_t idx, float v) {
    if constexpr (DTYPE == 0) {
        static_cast<float*>(p)[idx] = v;
    } else if constexpr (DTYPE == 1) {
        static_cast<__half*>(p)[idx] = __float2half_rn(v);
    } else {
        static_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16_rn(v);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void jt_ent_unpack2(uint32_t packed, float& a, float& b) {
    if constexpr (IS_BF16) {
        __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(&packed);
        float2 f = __bfloat1622float2(h);
        a = f.x; b = f.y;
    } else {
        __half2 h = *reinterpret_cast<const __half2*>(&packed);
        float2 f = __half22float2(h);
        a = f.x; b = f.y;
    }
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t jt_ent_pack2(float a, float b) {
    if constexpr (IS_BF16) {
        __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

struct JtEntOuter4 {
    int ndim;
    int64_t shape[4];
    int64_t stride[4];
    int64_t base_offset;
};

__device__ __forceinline__ int64_t jt_ent_row_offset(int64_t row, const JtEntOuter4& d) {
    if (d.ndim == 1) {
        return d.base_offset + row * d.stride[0];
    }
    if (d.ndim == 2) {
        int64_t r1 = row % d.shape[1];
        int64_t r0 = row / d.shape[1];
        return d.base_offset + r0 * d.stride[0] + r1 * d.stride[1];
    }
    int64_t off = d.base_offset;
    int64_t rem = row;
    #pragma unroll
    for (int i = 3; i >= 0; --i) {
        if (i < d.ndim) {
            int64_t idx = rem % d.shape[i];
            rem /= d.shape[i];
            off += idx * d.stride[i];
        }
    }
    return off;
}

template <int IEEE_NEG_INF>
__device__ __forceinline__ void jt_ent_add1(float& m, float& s, float& t, float& min_x, float v) {
    if constexpr (IEEE_NEG_INF) {
        min_x = fminf(min_x, v);
    }
    if (isnan(v) || isnan(m) || v == INFINITY) {
        m = NAN; s = NAN; t = NAN;
        return;
    }
    if (v == -INFINITY) {
        if constexpr (IEEE_NEG_INF) { m = NAN; s = NAN; t = NAN; }
        return;
    }
    if (s == 0.0f) {
        m = v; s = 1.0f; t = 0.0f;
    } else if (v > m) {
        float delta = m - v;
        float alpha = ::expf(delta);
        if (alpha > 0.0f) {
            t = (t + delta * s) * alpha;
            s = s * alpha + 1.0f;
        } else {
            t = 0.0f;
            s = 1.0f;
        }
        m = v;
    } else {
        float d = v - m;
        float e = ::expf(d);
        if (e > 0.0f) {
            s += e;
            t += d * e;
        }
    }
}

template <int IEEE_NEG_INF>
__device__ __forceinline__ void jt_ent_add4(
    float& m, float& s, float& t, float& min_x, float v0, float v1, float v2, float v3
) {
    if constexpr (IEEE_NEG_INF) {
        min_x = fminf(min_x, fminf(fminf(v0, v1), fminf(v2, v3)));
    }
    if (isnan(m) || isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) {
        m = NAN; s = NAN; t = NAN;
        return;
    }
    if constexpr (IEEE_NEG_INF) {
        if (v0 == -INFINITY || v1 == -INFINITY || v2 == -INFINITY || v3 == -INFINITY) {
            m = NAN; s = NAN; t = NAN;
            return;
        }
    }
    float lm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    if (lm == INFINITY) {
        m = NAN; s = NAN; t = NAN;
        return;
    }
    if (lm > -INFINITY) {
        if (lm > m) {
            if (s == 0.0f) {
                t = 0.0f;
            } else {
                float delta = m - lm;
                float alpha = ::expf(delta);
                if (alpha > 0.0f) {
                    t = (t + delta * s) * alpha;
                    s = s * alpha;
                } else {
                    s = 0.0f;
                    t = 0.0f;
                }
            }
            m = lm;
        }
        float d0 = v0 - m, e0 = ::expf(d0);
        float d1 = v1 - m, e1 = ::expf(d1);
        float d2 = v2 - m, e2 = ::expf(d2);
        float d3 = v3 - m, e3 = ::expf(d3);
        s += (e0 + e1) + (e2 + e3);
        t += ((e0 == 0.0f ? 0.0f : d0 * e0) + (e1 == 0.0f ? 0.0f : d1 * e1))
           + ((e2 == 0.0f ? 0.0f : d2 * e2) + (e3 == 0.0f ? 0.0f : d3 * e3));
    }
}

template <int IEEE_NEG_INF>
__device__ __forceinline__ void jt_ent_add8(
    float& m, float& s, float& t, float& min_x,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    if constexpr (IEEE_NEG_INF) {
        float mn0 = fminf(fminf(v0, v1), fminf(v2, v3));
        float mn1 = fminf(fminf(v4, v5), fminf(v6, v7));
        min_x = fminf(min_x, fminf(mn0, mn1));
        if (v0 == -INFINITY || v1 == -INFINITY || v2 == -INFINITY || v3 == -INFINITY
            || v4 == -INFINITY || v5 == -INFINITY || v6 == -INFINITY || v7 == -INFINITY) {
            m = NAN; s = NAN; t = NAN;
            return;
        }
    }
    if (isnan(m) || isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)
            || isnan(v4) || isnan(v5) || isnan(v6) || isnan(v7)) {
        m = NAN; s = NAN; t = NAN;
        return;
    }
    float lm = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                     fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    if (lm == INFINITY) {
        m = NAN; s = NAN; t = NAN;
        return;
    }
    if (lm > -INFINITY) {
        if (lm > m) {
            if (s == 0.0f) {
                t = 0.0f;
            } else {
                float delta = m - lm;
                float alpha = ::expf(delta);
                if (alpha > 0.0f) {
                    t = (t + delta * s) * alpha;
                    s = s * alpha;
                } else {
                    s = 0.0f;
                    t = 0.0f;
                }
            }
            m = lm;
        }
        float d0 = v0 - m, e0 = ::expf(d0);
        float d1 = v1 - m, e1 = ::expf(d1);
        float d2 = v2 - m, e2 = ::expf(d2);
        float d3 = v3 - m, e3 = ::expf(d3);
        float d4 = v4 - m, e4 = ::expf(d4);
        float d5 = v5 - m, e5 = ::expf(d5);
        float d6 = v6 - m, e6 = ::expf(d6);
        float d7 = v7 - m, e7 = ::expf(d7);
        s += ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
        t += ((e0 == 0.0f ? 0.0f : d0 * e0) + (e1 == 0.0f ? 0.0f : d1 * e1))
           + ((e2 == 0.0f ? 0.0f : d2 * e2) + (e3 == 0.0f ? 0.0f : d3 * e3))
           + ((e4 == 0.0f ? 0.0f : d4 * e4) + (e5 == 0.0f ? 0.0f : d5 * e5))
           + ((e6 == 0.0f ? 0.0f : d6 * e6) + (e7 == 0.0f ? 0.0f : d7 * e7));
    }
}

__device__ __forceinline__ void jt_ent_merge(
    float& m, float& s, float& t, float om, float os, float ot
) {
    if (isnan(m) || isnan(om)) {
        m = NAN; s = NAN; t = NAN;
        return;
    }
    if (os == 0.0f) return;
    if (s == 0.0f) {
        m = om; s = os; t = ot;
        return;
    }
    if (m >= om) {
        float delta = om - m;
        float alpha = ::expf(delta);
        if (alpha > 0.0f) {
            s += os * alpha;
            t += (ot + delta * os) * alpha;
        }
    } else {
        float delta = m - om;
        float alpha = ::expf(delta);
        if (alpha > 0.0f) {
            t = ot + (t + delta * s) * alpha;
            s = os + s * alpha;
        } else {
            t = ot;
            s = os;
        }
        m = om;
    }
}

template <int DTYPE, int THREADS, int SAVE_STATS, int IEEE_NEG_INF>
__global__ __launch_bounds__(THREADS) static void jt_fused_entropy_fwd_k(
    const void* __restrict__ xp, void* __restrict__ out_p,
    float* __restrict__ stats_p, int64_t N, int64_t C, float out_sign
) {
    constexpr int NWARPS = THREADS >> 5;
    __shared__ float sm_m[NWARPS];
    __shared__ float sm_s[NWARPS];
    __shared__ float sm_t[NWARPS];
    __shared__ float sm_min[NWARPS];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t base = row * C;
        float m = -INFINITY;
        float s = 0.0f;
        float t = 0.0f;
        float min_x = INFINITY;
        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + base;
            if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
                const int64_t c4 = C >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                for (int64_t i = tid; i < c4; i += THREADS) {
                    float4 v = rx4[i];
                    jt_ent_add4<IEEE_NEG_INF>(m, s, t, min_x, v.x, v.y, v.z, v.w);
                }
                for (int64_t c = (c4 << 2) + tid; c < C; c += THREADS) {
                    jt_ent_add1<IEEE_NEG_INF>(m, s, t, min_x, rx[c]);
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) jt_ent_add1<IEEE_NEG_INF>(m, s, t, min_x, rx[c]);
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
            if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
                const int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    jt_ent_unpack2<IS_BF16>(v.x, f0, f1);
                    jt_ent_unpack2<IS_BF16>(v.y, f2, f3);
                    jt_ent_unpack2<IS_BF16>(v.z, f4, f5);
                    jt_ent_unpack2<IS_BF16>(v.w, f6, f7);
                    jt_ent_add8<IEEE_NEG_INF>(m, s, t, min_x, f0, f1, f2, f3, f4, f5, f6, f7);
                }
                for (int64_t c = (c8 << 3) + tid; c < C; c += THREADS) {
                    jt_ent_add1<IEEE_NEG_INF>(m, s, t, min_x, jt_ent_load_f32<DTYPE>(xp, base + c));
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    jt_ent_add1<IEEE_NEG_INF>(m, s, t, min_x, jt_ent_load_f32<DTYPE>(xp, base + c));
                }
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, d);
            float os = __shfl_down_sync(0xffffffffu, s, d);
            float ot = __shfl_down_sync(0xffffffffu, t, d);
            jt_ent_merge(m, s, t, om, os, ot);
            if constexpr (IEEE_NEG_INF) {
                float omn = __shfl_down_sync(0xffffffffu, min_x, d);
                min_x = fminf(min_x, omn);
            }
        }
        if (lane == 0) {
            sm_m[wid] = m;
            sm_s[wid] = s;
            sm_t[wid] = t;
            if constexpr (IEEE_NEG_INF) sm_min[wid] = min_x;
        }
        __syncthreads();
        if (wid == 0) {
            m = (lane < NWARPS) ? sm_m[lane] : -INFINITY;
            s = (lane < NWARPS) ? sm_s[lane] : 0.0f;
            t = (lane < NWARPS) ? sm_t[lane] : 0.0f;
            if constexpr (IEEE_NEG_INF) min_x = (lane < NWARPS) ? sm_min[lane] : INFINITY;
            #pragma unroll
            for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, m, d);
                float os = __shfl_down_sync(0xffffffffu, s, d);
                float ot = __shfl_down_sync(0xffffffffu, t, d);
                jt_ent_merge(m, s, t, om, os, ot);
                if constexpr (IEEE_NEG_INF) {
                    float omn = __shfl_down_sync(0xffffffffu, min_x, d);
                    min_x = fminf(min_x, omn);
                }
            }
            if (lane == 0) {
                float log_s, H;
                if (s == 0.0f || isnan(m) || !isfinite(m)) {
                    m = NAN; log_s = NAN; H = NAN;
                } else {
                    log_s = ::logf(s);
                    H = log_s - (t / s);
                    if constexpr (IEEE_NEG_INF) {
                        // Preserve IEEE 0 * -inf = NaN when the minimum finite logit
                        // overflows log_softmax(x) to -inf upon narrowing to DTYPE
                        // (e.g. FP16 [65504, -65504] -> lp = [0, -inf] -> exp(lp)*lp = NaN).
                        float lp_min = (min_x - m) - log_s;
                        bool lp_overflow = !isfinite(lp_min);
                        if constexpr (DTYPE == 1) {
                            lp_overflow = lp_overflow || !isfinite(__half2float(__float2half_rn(lp_min)));
                        } else if constexpr (DTYPE == 2) {
                            lp_overflow = lp_overflow || !isfinite(__bfloat162float(__float2bfloat16_rn(lp_min)));
                        }
                        if (lp_overflow) H = NAN;
                    }
                }
                jt_ent_store_f32<DTYPE>(out_p, row, out_sign * H);
                if constexpr (SAVE_STATS) {
                    stats_p[row] = m;
                    stats_p[N + row] = log_s;
                    stats_p[2 * N + row] = H;
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Strided-outer last-dim-contiguous 1-pass online (logsumexp, sum(softmax*x))
// forward + backward kernels for generic vocab-scale RLHF entropy expressions
// (e.g. verl entropy_from_logits = logsumexp(x, -1) - sum(softmax(x, -1) * x, -1)).
// flags bit0 = NaN, bit1 = +inf, bit2 = -inf.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void jt_ld_add1(float& m, float& s, float& t, int& flags, float v) {
    if (isnan(v)) { flags |= 1; return; }
    if (v == INFINITY) { flags |= 2; return; }
    if (v == -INFINITY) { flags |= 4; return; }
    if (flags & 3) return;
    if (s == 0.0f) {
        m = v; s = 1.0f; t = 0.0f;
    } else if (v > m) {
        float delta = m - v;
        float alpha = ::expf(delta);
        if (alpha > 0.0f) {
            t = (t + delta * s) * alpha;
            s = s * alpha + 1.0f;
        } else {
            t = 0.0f;
            s = 1.0f;
        }
        m = v;
    } else {
        float d = v - m;
        float e = ::expf(d);
        if (e > 0.0f) {
            s += e;
            t += d * e;
        }
    }
}

__device__ __forceinline__ void jt_ld_add4(
    float& m, float& s, float& t, int& flags, float v0, float v1, float v2, float v3
) {
    if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) {
        flags |= 1;
        return;
    }
    if (v0 == -INFINITY || v1 == -INFINITY || v2 == -INFINITY || v3 == -INFINITY) {
        flags |= 4;
    }
    float lm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    if (lm == INFINITY) {
        flags |= 2;
        return;
    }
    if (flags & 3) return;
    if (lm > -INFINITY) {
        if (lm > m) {
            if (s == 0.0f) {
                t = 0.0f;
            } else {
                float delta = m - lm;
                float alpha = ::expf(delta);
                if (alpha > 0.0f) {
                    t = (t + delta * s) * alpha;
                    s = s * alpha;
                } else {
                    s = 0.0f;
                    t = 0.0f;
                }
            }
            m = lm;
        }
        float d0 = v0 - m, e0 = ::expf(d0);
        float d1 = v1 - m, e1 = ::expf(d1);
        float d2 = v2 - m, e2 = ::expf(d2);
        float d3 = v3 - m, e3 = ::expf(d3);
        s += (e0 + e1) + (e2 + e3);
        t += ((e0 == 0.0f ? 0.0f : d0 * e0) + (e1 == 0.0f ? 0.0f : d1 * e1))
           + ((e2 == 0.0f ? 0.0f : d2 * e2) + (e3 == 0.0f ? 0.0f : d3 * e3));
    }
}

__device__ __forceinline__ void jt_ld_add8(
    float& m, float& s, float& t, int& flags,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)
            || isnan(v4) || isnan(v5) || isnan(v6) || isnan(v7)) {
        flags |= 1;
        return;
    }
    if (v0 == -INFINITY || v1 == -INFINITY || v2 == -INFINITY || v3 == -INFINITY
            || v4 == -INFINITY || v5 == -INFINITY || v6 == -INFINITY || v7 == -INFINITY) {
        flags |= 4;
    }
    float lm = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                     fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    if (lm == INFINITY) {
        flags |= 2;
        return;
    }
    if (flags & 3) return;
    if (lm > -INFINITY) {
        if (lm > m) {
            if (s == 0.0f) {
                t = 0.0f;
            } else {
                float delta = m - lm;
                float alpha = ::expf(delta);
                if (alpha > 0.0f) {
                    t = (t + delta * s) * alpha;
                    s = s * alpha;
                } else {
                    s = 0.0f;
                    t = 0.0f;
                }
            }
            m = lm;
        }
        float d0 = v0 - m, e0 = ::expf(d0);
        float d1 = v1 - m, e1 = ::expf(d1);
        float d2 = v2 - m, e2 = ::expf(d2);
        float d3 = v3 - m, e3 = ::expf(d3);
        float d4 = v4 - m, e4 = ::expf(d4);
        float d5 = v5 - m, e5 = ::expf(d5);
        float d6 = v6 - m, e6 = ::expf(d6);
        float d7 = v7 - m, e7 = ::expf(d7);
        s += ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
        t += ((e0 == 0.0f ? 0.0f : d0 * e0) + (e1 == 0.0f ? 0.0f : d1 * e1))
           + ((e2 == 0.0f ? 0.0f : d2 * e2) + (e3 == 0.0f ? 0.0f : d3 * e3))
           + ((e4 == 0.0f ? 0.0f : d4 * e4) + (e5 == 0.0f ? 0.0f : d5 * e5))
           + ((e6 == 0.0f ? 0.0f : d6 * e6) + (e7 == 0.0f ? 0.0f : d7 * e7));
    }
}

__device__ __forceinline__ void jt_ld_merge(
    float& m, float& s, float& t, int& flags,
    float om, float os, float ot, int oflags
) {
    flags |= oflags;
    if ((flags & 3) || os == 0.0f) return;
    if (s == 0.0f) {
        m = om; s = os; t = ot;
        return;
    }
    if (m >= om) {
        float delta = om - m;
        float alpha = ::expf(delta);
        if (alpha > 0.0f) {
            s += os * alpha;
            t += (ot + delta * os) * alpha;
        }
    } else {
        float delta = m - om;
        float alpha = ::expf(delta);
        if (alpha > 0.0f) {
            t = ot + (t + delta * s) * alpha;
            s = os + s * alpha;
        } else {
            t = ot;
            s = os;
        }
        m = om;
    }
}

__device__ __forceinline__ float jt_ent_round_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// OUT_MODE: 0 = lse only (out0), 1 = dot only (out0), 2 = lse (out0) + dot (out1)
// For BF16 (DTYPE == 2) with OUT_MODE != 0, a second streaming pass preserves exact
// intermediate BF16 probability & product rounding (matching PyTorch (softmax(x)*x).sum(-1)
// even when large logits amplify BF16 sum(p) != 1.0) while keeping 0 extra VRAM.
template <int DTYPE, int THREADS, int OUT_MODE, int SAVE_STATS>
__global__ __launch_bounds__(THREADS) static void jt_online_lse_dot_fwd_k(
    const void* __restrict__ xp,
    void* __restrict__ out0_p,
    void* __restrict__ out1_p,
    float* __restrict__ stats_p,
    JtEntOuter4 outer_desc,
    int64_t N, int64_t C
) {
    constexpr int NWARPS = THREADS >> 5;
    __shared__ float sm_m[NWARPS];
    __shared__ float sm_s[NWARPS];
    __shared__ float sm_t[NWARPS];
    __shared__ int sm_f[NWARPS];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t base = jt_ent_row_offset(row, outer_desc);
        float m = -INFINITY;
        float s = 0.0f;
        float t = 0.0f;
        int flags = 0;
        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + base;
            if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
                const int64_t c4 = C >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                for (int64_t i = tid; i < c4; i += THREADS) {
                    float4 v = rx4[i];
                    jt_ld_add4(m, s, t, flags, v.x, v.y, v.z, v.w);
                }
                for (int64_t c = (c4 << 2) + tid; c < C; c += THREADS) {
                    jt_ld_add1(m, s, t, flags, rx[c]);
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    jt_ld_add1(m, s, t, flags, rx[c]);
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
            if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
                const int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    jt_ent_unpack2<IS_BF16>(v.x, f0, f1);
                    jt_ent_unpack2<IS_BF16>(v.y, f2, f3);
                    jt_ent_unpack2<IS_BF16>(v.z, f4, f5);
                    jt_ent_unpack2<IS_BF16>(v.w, f6, f7);
                    jt_ld_add8(m, s, t, flags, f0, f1, f2, f3, f4, f5, f6, f7);
                }
                for (int64_t c = (c8 << 3) + tid; c < C; c += THREADS) {
                    jt_ld_add1(m, s, t, flags, jt_ent_load_f32<DTYPE>(xp, base + c));
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    jt_ld_add1(m, s, t, flags, jt_ent_load_f32<DTYPE>(xp, base + c));
                }
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, d);
            float os = __shfl_down_sync(0xffffffffu, s, d);
            float ot = __shfl_down_sync(0xffffffffu, t, d);
            int of = __shfl_down_sync(0xffffffffu, flags, d);
            jt_ld_merge(m, s, t, flags, om, os, ot, of);
        }
        if (lane == 0) {
            sm_m[wid] = m;
            sm_s[wid] = s;
            sm_t[wid] = t;
            sm_f[wid] = flags;
        }
        __syncthreads();
        if (wid == 0) {
            m = (lane < NWARPS) ? sm_m[lane] : -INFINITY;
            s = (lane < NWARPS) ? sm_s[lane] : 0.0f;
            t = (lane < NWARPS) ? sm_t[lane] : 0.0f;
            flags = (lane < NWARPS) ? sm_f[lane] : 0;
            #pragma unroll
            for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, m, d);
                float os = __shfl_down_sync(0xffffffffu, s, d);
                float ot = __shfl_down_sync(0xffffffffu, t, d);
                int of = __shfl_down_sync(0xffffffffu, flags, d);
                jt_ld_merge(m, s, t, flags, om, os, ot, of);
            }
            if (lane == 0) {
                float lse_val, dot_val, save_m, save_ls, save_ts;
                if (flags & 1) {
                    lse_val = NAN; dot_val = NAN;
                    save_m = NAN; save_ls = NAN; save_ts = NAN;
                } else if (flags & 2) {
                    lse_val = INFINITY; dot_val = NAN;
                    save_m = INFINITY; save_ls = 0.0f; save_ts = NAN;
                } else if (s == 0.0f) {
                    lse_val = -INFINITY; dot_val = NAN;
                    save_m = NAN; save_ls = NAN; save_ts = NAN;
                } else {
                    float ls = ::logf(s);
                    lse_val = m + ls;
                    save_m = m;
                    save_ls = ls;
                    if constexpr (DTYPE == 2 && OUT_MODE != 0) {
                        // Store inv_s = 1/s in stats[2*N+row] for exact BF16 2-pass backward.
                        dot_val = NAN;
                        save_ts = 1.0f / s;
                    } else if (flags & 4) {
                        dot_val = NAN;
                        save_ts = NAN;
                    } else {
                        float ts = t / s;
                        dot_val = m + ts;
                        save_ts = ts;
                    }
                }
                if constexpr (DTYPE == 2 && OUT_MODE != 0) {
                    sm_m[0] = m;
                    sm_s[0] = s;
                    sm_f[0] = flags;
                    if constexpr (OUT_MODE == 2) {
                        jt_ent_store_f32<DTYPE>(out0_p, row, lse_val);
                    }
                } else if constexpr (OUT_MODE == 0) {
                    jt_ent_store_f32<DTYPE>(out0_p, row, lse_val);
                } else if constexpr (OUT_MODE == 1) {
                    jt_ent_store_f32<DTYPE>(out0_p, row, dot_val);
                } else {
                    jt_ent_store_f32<DTYPE>(out0_p, row, lse_val);
                    jt_ent_store_f32<DTYPE>(out1_p, row, dot_val);
                }
                if constexpr (SAVE_STATS) {
                    stats_p[row] = save_m;
                    stats_p[N + row] = save_ls;
                    stats_p[2 * N + row] = save_ts;
                }
            }
        }
        __syncthreads();
        if constexpr (DTYPE == 2 && OUT_MODE != 0) {
            const float row_m = sm_m[0];
            const float row_s = sm_s[0];
            const int row_flags = sm_f[0];
            if ((row_flags & 7) == 0 && row_s > 0.0f) {
                const float inv_s = 1.0f / row_s;
                float local_dot = 0.0f;
                auto acc_dot = [&](float xv) {
                    float p_bf16 = jt_ent_round_bf16(__fmul_rn(::expf(__fsub_rn(xv, row_m)), inv_s));
                    float prod_bf16 = jt_ent_round_bf16(__fmul_rn(p_bf16, xv));
                    local_dot = __fadd_rn(local_dot, prod_bf16);
                };
                const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
                if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
                    const int64_t c8 = C >> 3;
                    const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                    for (int64_t i = tid; i < c8; i += THREADS) {
                        uint4 v = rx8[i];
                        float f0, f1, f2, f3, f4, f5, f6, f7;
                        jt_ent_unpack2<true>(v.x, f0, f1);
                        jt_ent_unpack2<true>(v.y, f2, f3);
                        jt_ent_unpack2<true>(v.z, f4, f5);
                        jt_ent_unpack2<true>(v.w, f6, f7);
                        acc_dot(f0); acc_dot(f1); acc_dot(f2); acc_dot(f3);
                        acc_dot(f4); acc_dot(f5); acc_dot(f6); acc_dot(f7);
                    }
                    for (int64_t c = (c8 << 3) + tid; c < C; c += THREADS) {
                        acc_dot(jt_ent_load_f32<2>(xp, base + c));
                    }
                } else {
                    for (int64_t c = tid; c < C; c += THREADS) {
                        acc_dot(jt_ent_load_f32<2>(xp, base + c));
                    }
                }
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    local_dot = __fadd_rn(local_dot, __shfl_down_sync(0xffffffffu, local_dot, d));
                }
                if (lane == 0) sm_t[wid] = local_dot;
                __syncthreads();
                if (wid == 0) {
                    float dsum = (lane < NWARPS) ? sm_t[lane] : 0.0f;
                    #pragma unroll
                    for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                        dsum = __fadd_rn(dsum, __shfl_down_sync(0xffffffffu, dsum, d));
                    }
                    if (lane == 0) {
                        if constexpr (OUT_MODE == 1) jt_ent_store_f32<2>(out0_p, row, dsum);
                        else jt_ent_store_f32<2>(out1_p, row, dsum);
                    }
                }
            } else {
                if (tid == 0) {
                    if constexpr (OUT_MODE == 1) jt_ent_store_f32<2>(out0_p, row, NAN);
                    else jt_ent_store_f32<2>(out1_p, row, NAN);
                }
            }
            __syncthreads();
        }
    }
}

// BWD_MODE: 0 = logsumexp bwd (g * p), 1 = sum(softmax(x)*x) bwd
// For BF16 BWD_MODE == 1, a 2-pass kernel preserves exact intermediate BF16 rounding of
// pd = softmax(x), dp = g * x, dx_direct = g * pd, and dx_sm = pd * (dp - sum(dp * pd)).
template <int DTYPE, int THREADS, int BWD_MODE>
__global__ __launch_bounds__(THREADS) static void jt_online_lse_dot_bwd_k(
    const void* __restrict__ xp,
    const void* __restrict__ saved_p,
    const float* __restrict__ grad_p,
    void* __restrict__ dxp,
    JtEntOuter4 outer_desc,
    int64_t N, int64_t C
) {
    // Logsumexp saves its rounded output. Only the dot product uses FP32 stats.
    const float* stats_p = static_cast<const float*>(saved_p);
    const int tid = threadIdx.x;
    if constexpr (DTYPE == 2 && BWD_MODE == 1) {
        constexpr int NWARPS = THREADS >> 5;
        __shared__ float sm_dot[NWARPS];
        const int lane = tid & 31;
        const int wid = tid >> 5;
        for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
            const int64_t x_base = jt_ent_row_offset(row, outer_desc);
            const int64_t y_base = row * C;
            const float m = stats_p[row];
            const float inv_s = stats_p[2 * N + row];
            const float g_bf16 = jt_ent_round_bf16(grad_p[row]);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + x_base;
            uint16_t* rdx = static_cast<uint16_t*>(dxp) + y_base;
            // Pass 1: exact sum_j (bf16(g * x_j) * bf16(softmax(x)_j)) in FP32
            float local_dot = 0.0f;
            auto acc_dp_p = [&](float xv) {
                float p_bf16 = jt_ent_round_bf16(__fmul_rn(::expf(__fsub_rn(xv, m)), inv_s));
                float dp_bf16 = jt_ent_round_bf16(__fmul_rn(g_bf16, xv));
                local_dot = __fadd_rn(local_dot, __fmul_rn(dp_bf16, p_bf16));
            };
            if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
                const int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    jt_ent_unpack2<true>(v.x, f0, f1);
                    jt_ent_unpack2<true>(v.y, f2, f3);
                    jt_ent_unpack2<true>(v.z, f4, f5);
                    jt_ent_unpack2<true>(v.w, f6, f7);
                    acc_dp_p(f0); acc_dp_p(f1); acc_dp_p(f2); acc_dp_p(f3);
                    acc_dp_p(f4); acc_dp_p(f5); acc_dp_p(f6); acc_dp_p(f7);
                }
                for (int64_t c = (c8 << 3) + tid; c < C; c += THREADS) {
                    acc_dp_p(jt_ent_load_f32<2>(xp, x_base + c));
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    acc_dp_p(jt_ent_load_f32<2>(xp, x_base + c));
                }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                local_dot = __fadd_rn(local_dot, __shfl_down_sync(0xffffffffu, local_dot, d));
            }
            if (lane == 0) sm_dot[wid] = local_dot;
            __syncthreads();
            if (wid == 0) {
                float sdot = (lane < NWARPS) ? sm_dot[lane] : 0.0f;
                #pragma unroll
                for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                    sdot = __fadd_rn(sdot, __shfl_down_sync(0xffffffffu, sdot, d));
                }
                if (lane == 0) sm_dot[0] = sdot;
            }
            __syncthreads();
            const float sum_dp_p = sm_dot[0];
            const bool sum_finite = isfinite(sum_dp_p);
            // Pass 2: dx = bf16(bf16(g * p_bf16) + bf16(p_bf16 * (dp_bf16 - sum_dp_p)))
            auto eval_bf16_dot_grad = [&](float xv) -> float {
                float p_bf16 = jt_ent_round_bf16(__fmul_rn(::expf(__fsub_rn(xv, m)), inv_s));
                float dp_bf16 = jt_ent_round_bf16(__fmul_rn(g_bf16, xv));
                float dx_direct = jt_ent_round_bf16(__fmul_rn(g_bf16, p_bf16));
                float dx_sm = (p_bf16 == 0.0f && isfinite(dp_bf16) && sum_finite)
                    ? 0.0f
                    : jt_ent_round_bf16(__fmul_rn(p_bf16, __fsub_rn(dp_bf16, sum_dp_p)));
                return jt_ent_round_bf16(__fadd_rn(dx_direct, dx_sm));
            };
            if (((reinterpret_cast<uintptr_t>(rx) | reinterpret_cast<uintptr_t>(rdx)) & 15u) == 0u) {
                const int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                uint4* rdx8 = reinterpret_cast<uint4*>(rdx);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    jt_ent_unpack2<true>(v.x, f0, f1);
                    jt_ent_unpack2<true>(v.y, f2, f3);
                    jt_ent_unpack2<true>(v.z, f4, f5);
                    jt_ent_unpack2<true>(v.w, f6, f7);
                    rdx8[i] = make_uint4(
                        jt_ent_pack2<true>(eval_bf16_dot_grad(f0), eval_bf16_dot_grad(f1)),
                        jt_ent_pack2<true>(eval_bf16_dot_grad(f2), eval_bf16_dot_grad(f3)),
                        jt_ent_pack2<true>(eval_bf16_dot_grad(f4), eval_bf16_dot_grad(f5)),
                        jt_ent_pack2<true>(eval_bf16_dot_grad(f6), eval_bf16_dot_grad(f7)));
                }
                for (int64_t c = (c8 << 3) + tid; c < C; c += THREADS) {
                    jt_ent_store_f32<2>(dxp, y_base + c, eval_bf16_dot_grad(jt_ent_load_f32<2>(xp, x_base + c)));
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    jt_ent_store_f32<2>(dxp, y_base + c, eval_bf16_dot_grad(jt_ent_load_f32<2>(xp, x_base + c)));
                }
            }
            __syncthreads();
        }
        return;
    }
    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t x_base = jt_ent_row_offset(row, outer_desc);
        const int64_t y_base = row * C;
        const float m = BWD_MODE == 0 ? jt_ent_load_f32<DTYPE>(saved_p, row) : stats_p[row];
        const float log_s = BWD_MODE == 1 ? stats_p[N + row] : 0.0f;
        const float t_over_s = BWD_MODE == 1 ? stats_p[2 * N + row] : 0.0f;
        const float g = grad_p[row];
        const bool ts_finite = isfinite(t_over_s);
        auto eval_grad = [&](float xv) -> float {
            float d = xv - m;
            if constexpr (BWD_MODE == 0) {
                // Match Torch's g * exp(x - result), including intermediate rounding.
                if constexpr (DTYPE == 2)
                    return g * jt_ent_round_bf16(::expf(jt_ent_round_bf16(d)));
                if constexpr (DTYPE == 1)
                    return g * __half2float(__float2half_rn(::expf(__half2float(__float2half_rn(d)))));
                return g * ::expf(d);
            } else {
                float p = ::expf(d - log_s);
                float term = (p == 0.0f && ts_finite) ? 0.0f : (p * (1.0f + d - t_over_s));
                return g * term;
            }
        };
        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + x_base;
            float* rdx = static_cast<float*>(dxp) + y_base;
            if (((reinterpret_cast<uintptr_t>(rx) | reinterpret_cast<uintptr_t>(rdx)) & 15u) == 0u) {
                const int64_t c4 = C >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                float4* rdx4 = reinterpret_cast<float4*>(rdx);
                for (int64_t i = tid; i < c4; i += THREADS) {
                    float4 v = rx4[i];
                    rdx4[i] = make_float4(
                        eval_grad(v.x), eval_grad(v.y),
                        eval_grad(v.z), eval_grad(v.w));
                }
                for (int64_t c = (c4 << 2) + tid; c < C; c += THREADS) {
                    rdx[c] = eval_grad(rx[c]);
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    rdx[c] = eval_grad(rx[c]);
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + x_base;
            uint16_t* rdx = static_cast<uint16_t*>(dxp) + y_base;
            if (((reinterpret_cast<uintptr_t>(rx) | reinterpret_cast<uintptr_t>(rdx)) & 15u) == 0u) {
                const int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                uint4* rdx8 = reinterpret_cast<uint4*>(rdx);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    jt_ent_unpack2<IS_BF16>(v.x, f0, f1);
                    jt_ent_unpack2<IS_BF16>(v.y, f2, f3);
                    jt_ent_unpack2<IS_BF16>(v.z, f4, f5);
                    jt_ent_unpack2<IS_BF16>(v.w, f6, f7);
                    rdx8[i] = make_uint4(
                        jt_ent_pack2<IS_BF16>(eval_grad(f0), eval_grad(f1)),
                        jt_ent_pack2<IS_BF16>(eval_grad(f2), eval_grad(f3)),
                        jt_ent_pack2<IS_BF16>(eval_grad(f4), eval_grad(f5)),
                        jt_ent_pack2<IS_BF16>(eval_grad(f6), eval_grad(f7)));
                }
                for (int64_t c = (c8 << 3) + tid; c < C; c += THREADS) {
                    jt_ent_store_f32<DTYPE>(dxp, y_base + c, eval_grad(jt_ent_load_f32<DTYPE>(xp, x_base + c)));
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    jt_ent_store_f32<DTYPE>(dxp, y_base + c, eval_grad(jt_ent_load_f32<DTYPE>(xp, x_base + c)));
                }
            }
        }
    }
}
"""


@lru_cache(maxsize=32)
def _fused_entropy_fwd_src(dtype_id, save_stats, threads, ieee_neg_inf=0):
    stats_arg = "reinterpret_cast<float*>(out1_p)" if save_stats else "nullptr"
    return f"""
    const int64_t N = (int64_t)data.at("N");
    const int64_t C = (int64_t)data.at("C");
    const float out_sign = (float)data.at("sign");
    if (N <= 0 || C <= 0) return;
    const int blocks = (int)std::min<int64_t>(N, 65535);
    jt_fused_entropy_fwd_k<{dtype_id}, {threads}, {save_stats}, {int(bool(ieee_neg_inf))}><<<blocks, {threads}>>>(
        in0_p, out0_p, {stats_arg}, N, C, out_sign);
    CHECK(0 == cudaGetLastError());
    """


@lru_cache(maxsize=48)
def _lse_dot_fwd_src(dtype_id, out_mode, save_stats, threads):
    out1_arg = "out1_p" if out_mode == 2 else "nullptr"
    if save_stats:
        stats_arg = "reinterpret_cast<float*>(out2_p)" if out_mode == 2 else "reinterpret_cast<float*>(out1_p)"
    else:
        stats_arg = "nullptr"
    return f"""
    const int64_t N = (int64_t)data.at("N");
    const int64_t C = (int64_t)data.at("C");
    if (N <= 0 || C <= 0) return;
    JtEntOuter4 desc;
    desc.ndim = (int)data.at("ondim");
    desc.base_offset = (int64_t)data.at("boff");
    desc.shape[0] = (int64_t)data.at("s0");
    desc.shape[1] = (int64_t)data.at("s1");
    desc.shape[2] = (int64_t)data.at("s2");
    desc.shape[3] = (int64_t)data.at("s3");
    desc.stride[0] = (int64_t)data.at("st0");
    desc.stride[1] = (int64_t)data.at("st1");
    desc.stride[2] = (int64_t)data.at("st2");
    desc.stride[3] = (int64_t)data.at("st3");
    const int blocks = (int)std::min<int64_t>(N, 65535);
    jt_online_lse_dot_fwd_k<{dtype_id}, {threads}, {out_mode}, {save_stats}><<<blocks, {threads}>>>(
        in0_p, out0_p, {out1_arg}, {stats_arg}, desc, N, C);
    CHECK(0 == cudaGetLastError());
    """


@lru_cache(maxsize=24)
def _lse_dot_bwd_src(dtype_id, bwd_mode, threads):
    return f"""
    const int64_t N = (int64_t)data.at("N");
    const int64_t C = (int64_t)data.at("C");
    if (N <= 0 || C <= 0) return;
    JtEntOuter4 desc;
    desc.ndim = (int)data.at("ondim");
    desc.base_offset = (int64_t)data.at("boff");
    desc.shape[0] = (int64_t)data.at("s0");
    desc.shape[1] = (int64_t)data.at("s1");
    desc.shape[2] = (int64_t)data.at("s2");
    desc.shape[3] = (int64_t)data.at("s3");
    desc.stride[0] = (int64_t)data.at("st0");
    desc.stride[1] = (int64_t)data.at("st1");
    desc.stride[2] = (int64_t)data.at("st2");
    desc.stride[3] = (int64_t)data.at("st3");
    const int blocks = (int)std::min<int64_t>(N, 65535);
    jt_online_lse_dot_bwd_k<{dtype_id}, {threads}, {bwd_mode}><<<blocks, {threads}>>>(
        in0_p, in1_p, reinterpret_cast<const float*>(in2_p),
        out0_p, desc, N, C);
    CHECK(0 == cudaGetLastError());
    """


_ENT_DTYPE_IDS = {"float32": 0, "float16": 1, "bfloat16": 2}
_PURE_VIEW_OPS = frozenset(("getitem", "reshape", "transpose", "broadcast_to", "clone"))


def _resolve_last_dim_read_source(x):
    """Resolve a zero-copy contiguous read buffer + strided outer layout for ``x``.

    Returns ``(read_buf, base_offset, outer_shape, outer_strides, N, C)`` when
    ``x`` is CUDA FP32/FP16/BF16 with contiguous last dim (``stride[-1] == 1``)
    and ``<= 4`` coalesced outer axes, without ever copying ``x`` to contiguous storage.
    """
    if not isinstance(x, jt.Var) or x.ndim < 1 or x.placement_backend != 1:
        return None
    dname = _dtype_name(x.dtype)
    if dname not in _ENT_DTYPE_IDS:
        return None
    shape = tuple(int(d) for d in x.shape)
    C = shape[-1]
    numel = int(x.numel())
    if C <= 0 or numel <= 0:
        return None
    N = numel // C
    if x._storage_is_contiguous():
        return (x, 0, (N,), (C,), N, C)
    if not x._is_view() or len(shape) < 2:
        return None
    x._resolve_dynamic_layout_if_needed()
    strides = tuple(int(s) for s in x._storage_strides())
    off = int(x._storage_offset())
    if len(strides) != len(shape) or off < 0:
        return None
    if C > 1 and strides[-1] != 1:
        return None
    if any(s < 0 for s in strides):
        return None
    max_idx = off
    for d, s in zip(shape, strides):
        max_idx += (d - 1) * s
    read_buf = None
    if x.is_finished:
        flat = x._storage_flat_view()
        if (isinstance(flat, jt.Var) and flat._storage_is_contiguous()
                and int(flat._storage_offset()) == 0
                and flat.dtype == x.dtype and flat.placement_backend == x.placement_backend
                and flat.device_id == x.device_id and max_idx < int(flat.numel())):
            read_buf = flat
    else:
        base = x._storage_view_base_object()
        if (isinstance(base, jt.Var) and base._storage_is_contiguous()
                and int(base._storage_offset()) == 0
                and base.dtype == x.dtype and base.placement_backend == x.placement_backend
                and base.device_id == x.device_id and max_idx < int(base.numel())):
            cur = x
            for _ in range(6):
                if cur.id == base.id:
                    break
                if cur.is_finished or cur._producer_op() not in _PURE_VIEW_OPS:
                    cur = None
                    break
                ins = cur._inputs()
                if len(ins) != 1:
                    cur = None
                    break
                cur = ins[0]
            if cur is not None and cur.id == base.id:
                read_buf = base
    if read_buf is None:
        return None
    # Coalesce adjacent contiguous outer dims and skip singletons.
    outer_shape = []
    outer_strides = []
    for d, s in zip(shape[:-1], strides[:-1]):
        if d == 1:
            continue
        if outer_shape and outer_strides[-1] == s * d:
            outer_shape[-1] *= d
            outer_strides[-1] = s
        else:
            outer_shape.append(d)
            outer_strides.append(s)
    if not outer_shape:
        outer_shape = [1]
        outer_strides = [0]
    if len(outer_shape) > 4:
        return None
    return (read_buf, off, tuple(outer_shape), tuple(outer_strides), N, C)


def _pack_outer_data(N, C, off, outer_shape, outer_strides):
    nd = len(outer_shape)
    s = list(outer_shape) + [1] * (4 - nd)
    st = list(outer_strides) + [0] * (4 - nd)
    return {
        "N": int(N), "C": int(C), "ondim": int(nd), "boff": int(off),
        "s0": int(s[0]), "s1": int(s[1]), "s2": int(s[2]), "s3": int(s[3]),
        "st0": int(st[0]), "st1": int(st[1]), "st2": int(st[2]), "st3": int(st[3]),
    }


def _launch_lse_dot_fwd(read_buf, off, outer_shape, outer_strides, N, C, out_shape, dtype, out_mode, save_stats):
    dname = _dtype_name(dtype)
    dtype_id = _ENT_DTYPE_IDS[dname]
    threads = 512 if C >= 4096 else 256
    data = _pack_outer_data(N, C, off, outer_shape, outer_strides)
    src = _lse_dot_fwd_src(dtype_id, out_mode, 1 if save_stats else 0, threads)
    if out_mode == 2:
        if save_stats:
            return jt.code(
                [out_shape, out_shape, (3, int(N))],
                [dtype, dtype, "float32"],
                [read_buf],
                data=data,
                cuda_header=_FUSED_ENTROPY_HEADER,
                cuda_src=src,
                backend="cuda",
            )
        return jt.code(
            [out_shape, out_shape],
            [dtype, dtype],
            [read_buf],
            data=data,
            cuda_header=_FUSED_ENTROPY_HEADER,
            cuda_src=src,
            backend="cuda",
        )
    if save_stats:
        return jt.code(
            [out_shape, (3, int(N))],
            [dtype, "float32"],
            [read_buf],
            data=data,
            cuda_header=_FUSED_ENTROPY_HEADER,
            cuda_src=src,
            backend="cuda",
        )
    return jt.code(
        out_shape,
        dtype,
        [read_buf],
        data=data,
        cuda_header=_FUSED_ENTROPY_HEADER,
        cuda_src=src,
        backend="cuda",
    )


def _launch_lse_dot_bwd(read_buf, saved, grad_out, off, outer_shape, outer_strides, N, C, x_shape, x_dtype, bwd_mode):
    dname = _dtype_name(x_dtype)
    dtype_id = _ENT_DTYPE_IDS[dname]
    threads = 512 if C >= 4096 else 256
    data = _pack_outer_data(N, C, off, outer_shape, outer_strides)
    g_f32 = grad_out if _dtype_name(grad_out.dtype) == "float32" else grad_out.cast("float32")
    if not g_f32._storage_is_contiguous():
        g_f32 = g_f32.contiguous()
    g_flat = g_f32.reshape((int(N),))
    return jt.code(
        x_shape,
        x_dtype,
        [read_buf, saved, g_flat],
        data=data,
        cuda_header=_FUSED_ENTROPY_HEADER,
        cuda_src=_lse_dot_bwd_src(dtype_id, bwd_mode, threads),
        backend="cuda",
    )


def _evict_lse_companion(x_ptr, token):
    cur = _PENDING_LSE_COMPANION.get(x_ptr)
    if cur is not None and cur[0] is token:
        _PENDING_LSE_COMPANION.pop(x_ptr, None)


def _record_lse_companion(x, read_buf, off, outer_shape, outer_strides, N, C, dot_raw, stats_raw):
    if len(_PENDING_LSE_COMPANION) >= _PENDING_LSE_COMPANION_MAX:
        _PENDING_LSE_COMPANION.pop(next(iter(_PENDING_LSE_COMPANION)))
    x_ptr = x.var_ptr
    token = object()
    # Never hold a strong reference to `x` or `read_buf` in the global cache so
    # discarded graphs collect immediately without pinning inputs or base storage.
    stored_buf_ref = None
    if read_buf is not x:
        try:
            stored_buf_ref = weakref.ref(read_buf)
        except TypeError:
            return
    _PENDING_LSE_COMPANION[x_ptr] = (
        token,
        x.id,
        tuple(x._saved_storage_version()),
        read_buf.id,
        tuple(read_buf._saved_storage_version()),
        tuple(int(d) for d in x.shape),
        _dtype_name(x.dtype),
        stored_buf_ref,
        off,
        outer_shape,
        outer_strides,
        N,
        C,
        dot_raw,
        stats_raw,
    )
    try:
        weakref.finalize(x, _evict_lse_companion, x_ptr, token)
    except TypeError:
        pass


def _lookup_lse_companion(x, need_stats):
    if not _PENDING_LSE_COMPANION or not isinstance(x, jt.Var):
        return None
    x_ptr = x.var_ptr
    entry = _PENDING_LSE_COMPANION.get(x_ptr)
    if entry is None:
        return None
    (_tok, x_id, x_ver, buf_id, buf_ver, x_shape, dname,
     stored_buf_ref, off, outer_shape, outer_strides, N, C, dot_raw, stats_raw) = entry
    if stored_buf_ref is None:
        read_buf = x
    else:
        read_buf = stored_buf_ref()
        if read_buf is None:
            _PENDING_LSE_COMPANION.pop(x_ptr, None)
            return None
    if (x.id != x_id or tuple(x._saved_storage_version()) != x_ver
            or read_buf.id != buf_id or tuple(read_buf._saved_storage_version()) != buf_ver
            or tuple(int(d) for d in x.shape) != x_shape
            or _dtype_name(x.dtype) != dname):
        _PENDING_LSE_COMPANION.pop(x_ptr, None)
        return None
    if need_stats and stats_raw is None:
        return None
    _PENDING_LSE_COMPANION.pop(x_ptr, None)
    return (read_buf, off, outer_shape, outer_strides, N, C, dot_raw, stats_raw)


def _need_create_graph(grad_out):
    import sys
    ag_mod = sys.modules.get("jittor.compat.torch.autograd")
    cg = ag_mod._backward_create_graph.get() if ag_mod is not None else None
    return (cg is True) or (cg is None and (not jt.flags.no_grad) and grad_out.requires_grad)


class _StridedLogSumExpVJP(jt.Function):
    """Use the returned logsumexp for both the first VJP and its derivative."""

    def execute(self, x, seed, lse):
        self.x, self.seed, self.lse = x, seed, lse
        return jt.exp(x - lse) * seed

    def grad(self, direction):
        p = jt.exp(self.x - self.lse)
        dot = (p * direction).sum(-1, keepdims=True)
        return self.seed * p * (direction - dot), dot, None


class _FusedStridedLogSumExp(jt.Function):
    """Zero-copy strided-outer last-dim online ``logsumexp`` (optionally piggybacking ``sum(softmax*x)``)."""

    def __init__(self, x_orig, read_buf, off, outer_shape, outer_strides, N, C, keepdim, compute_dot):
        from jittor.backends.cuda.kernels.indexing.gather_cuda import _collect_saved_version_checks
        self._x_orig = x_orig
        self._read_buf = read_buf
        self._off = off
        self._outer_shape = outer_shape
        self._outer_strides = outer_strides
        self._N = N
        self._C = C
        self._x_shape = tuple(int(d) for d in x_orig.shape)
        self._x_dtype = x_orig.dtype
        self._keepdim = bool(keepdim)
        self._compute_dot = bool(compute_dot)
        self._saved_ver_checks = _collect_saved_version_checks(x_orig, read_buf)
        self._out_raw_ver_checks = ()
        self._weak_out_ver_checks = ()

    def execute(self, x_taped):
        from jittor.backends.cuda.kernels.indexing.gather_cuda import _collect_saved_version_checks
        self._saved_x = x_taped
        base_shape = self._x_shape[:-1]
        out_shape = base_shape + ((1,) if self._keepdim else ())
        buf_in = self._read_buf.detach()
        buf_in.start_grad()
        if self._compute_dot:
            lse_raw, dot_raw, stats_raw = _launch_lse_dot_fwd(
                buf_in, self._off, self._outer_shape, self._outer_strides,
                self._N, self._C, base_shape, self._x_dtype, out_mode=2, save_stats=True,
            )
            stats_raw.stop_grad()
            if self._x_orig is not None:
                _record_lse_companion(
                    self._x_orig, self._read_buf, self._off, self._outer_shape,
                    self._outer_strides, self._N, self._C, dot_raw, stats_raw,
                )
                self._x_orig = None
            out_raw = lse_raw.reshape(out_shape) if self._keepdim else lse_raw
        else:
            self._x_orig = None
            out_raw = _launch_lse_dot_fwd(
                buf_in, self._off, self._outer_shape, self._outer_strides,
                self._N, self._C, out_shape, self._x_dtype, out_mode=0, save_stats=False,
            )
        # Keep the untaped result to avoid a reference cycle through the FunctionOp.
        self._lse = out_raw.detach()
        self._out_raw_ver_checks = _collect_saved_version_checks(out_raw)
        return out_raw

    def grad(self, grad_out):
        if grad_out is None:
            return None
        from jittor.backends.cuda.kernels.indexing.gather_cuda import (
            _assert_saved_versions_intact,
            _assert_weak_saved_versions_intact,
        )
        _assert_saved_versions_intact(self._saved_ver_checks)
        _assert_saved_versions_intact(self._out_raw_ver_checks)
        _assert_weak_saved_versions_intact(self._weak_out_ver_checks)
        if _need_create_graph(grad_out):
            with jt.enable_grad(), jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                shape = self._x_shape[:-1] + (1,)
                seed = grad_out.cast(self._x_dtype).reshape(shape)
                return _StridedLogSumExpVJP()(self._saved_x, seed, self._lse.reshape(shape))
        dx = _launch_lse_dot_bwd(
            self._read_buf.detach(), self._lse, grad_out.detach(),
            self._off, self._outer_shape, self._outer_strides,
            self._N, self._C, self._x_shape, self._x_dtype, bwd_mode=0,
        )
        dx.stop_grad()
        return dx


class _FusedStridedSoftmaxDot(jt.Function):
    """Fused ``sum(softmax(x, -1) * x, -1)`` avoiding full-vocab softmax materialization."""

    def __init__(self, orig_pd, x_orig, orig_u, read_buf, off, outer_shape, outer_strides, N, C, keepdim,
                 precomputed_dot=None, precomputed_stats=None):
        from jittor.backends.cuda.kernels.indexing.gather_cuda import _collect_saved_version_checks
        try:
            self._orig_pd_ref = weakref.ref(orig_pd)
        except TypeError:
            self._orig_pd_ref = None
        self._pd_id = orig_pd.id
        self._pd_ptr = orig_pd.var_ptr
        try:
            self._orig_u_ref = weakref.ref(orig_u)
        except TypeError:
            self._orig_u_ref = None
        self._u_id = orig_u.id
        self._u_ptr = orig_u.var_ptr
        self._read_buf = read_buf
        self._off = off
        self._outer_shape = outer_shape
        self._outer_strides = outer_strides
        self._N = N
        self._C = C
        self._x_shape = tuple(int(d) for d in x_orig.shape)
        self._x_dtype = x_orig.dtype
        self._keepdim = bool(keepdim)
        self._pre_dot = precomputed_dot
        self._pre_stats = precomputed_stats
        # PyTorch MulBackward saves both pd and x; track orig_pd alongside x_orig/read_buf.
        self._saved_ver_checks = _collect_saved_version_checks(orig_pd, x_orig, read_buf)

    def execute(self, pd_taped, x_taped, u_taped):
        self._saved_pd = pd_taped
        self._saved_x = x_taped
        base_shape = self._x_shape[:-1]
        out_shape = base_shape + ((1,) if self._keepdim else ())
        if self._pre_dot is not None and self._pre_stats is not None:
            self._stats = self._pre_stats
            dot_raw = self._pre_dot
            return dot_raw.reshape(out_shape) if self._keepdim else dot_raw
        buf_in = self._read_buf.detach()
        buf_in.start_grad()
        dot_raw, stats_raw = _launch_lse_dot_fwd(
            buf_in, self._off, self._outer_shape, self._outer_strides,
            self._N, self._C, out_shape, self._x_dtype, out_mode=1, save_stats=True,
        )
        stats_raw.stop_grad()
        self._stats = stats_raw
        return dot_raw

    def grad(self, grad_out):
        if grad_out is None:
            return None, None, None
        from jittor.backends.cuda.kernels.indexing.gather_cuda import (
            _assert_saved_versions_intact,
            _is_lp_grad_observed,
        )
        _assert_saved_versions_intact(self._saved_ver_checks)
        if _is_lp_grad_observed(self._orig_u_ref, self._u_id, self._u_ptr):
            g = grad_out if grad_out.dtype == self._x_dtype else grad_out.cast(self._x_dtype)
            if not self._keepdim:
                g = g.unsqueeze(-1)
            return None, None, g.broadcast(self._x_shape)
        if _is_lp_grad_observed(self._orig_pd_ref, self._pd_id, self._pd_ptr):
            g = grad_out if grad_out.dtype == self._x_dtype else grad_out.cast(self._x_dtype)
            if not self._keepdim:
                g = g.unsqueeze(-1)
            return g * self._saved_x, g * self._saved_pd, None
        if _need_create_graph(grad_out):
            with jt.enable_grad():
                p = _BACKEND_SOFTMAX(self._saved_x, -1, False)
                if p is None:
                    p = jt.nn.softmax(self._saved_x, dim=-1)
                dname = _dtype_name(self._x_dtype)
                g = grad_out if grad_out.dtype == self._x_dtype else grad_out.cast(self._x_dtype)
                if not self._keepdim:
                    g = g.unsqueeze(-1)
                if dname != "float32":
                    # Preserve intermediate BF16 probability & dp rounding while guarding
                    # 0 * (-inf) overflow on finite extreme logits (e.g. [3e38, -3e38])
                    # across both 1st-order and 2nd-order HVP backward.
                    dp = g * self._saved_x
                    dx_direct = g * p
                    pf = p.cast("float32")
                    dpf = dp.cast("float32")
                    zero_p_finite_dp = (pf.detach() == 0.0) & jt.isfinite(dpf.detach())
                    dpf_safe = jt.where(zero_p_finite_dp, 0.0, dpf)
                    sum_dp_p = (dpf_safe * pf).sum(-1, keepdims=True)
                    zero_p_finite = zero_p_finite_dp & jt.isfinite(sum_dp_p.detach())
                    diff = jt.where(zero_p_finite, 0.0, dpf_safe - sum_dp_p)
                    dx_sm = (pf * diff).cast(self._x_dtype)
                    dx = dx_direct + dx_sm
                else:
                    # Center x - max(x) for large-offset stability, and mask zero-probability
                    # finite entries so finite subtraction overflow (e.g. -3e38 - 3e38 = -inf)
                    # never forms 0 * -inf = NaN, while preserving true Inf/NaN semantics.
                    m = self._saved_x.max(-1, keepdims=True).detach()
                    zero_p_finite = (p.detach() == 0.0) & jt.isfinite(self._saved_x.detach())
                    xc = jt.where(zero_p_finite, 0.0, self._saved_x - m)
                    e = (p * xc).sum(-1, keepdims=True)
                    dx = g * p * (1.0 + (xc - e))
                return None, dx, None
        dx = _launch_lse_dot_bwd(
            self._read_buf.detach(), self._stats, grad_out.detach(),
            self._off, self._outer_shape, self._outer_strides,
            self._N, self._C, self._x_shape, self._x_dtype, bwd_mode=1,
        )
        dx.stop_grad()
        return None, dx, None


def _supports_logsumexp_cuda(x, dim=-1, keepdim=False):
    if not isinstance(x, jt.Var) or x.ndim < 1 or x.placement_backend != 1:
        return False
    if type(dim) is not int:
        return False
    norm_dim = dim + x.ndim if dim < 0 else dim
    if norm_dim != x.ndim - 1:
        return False
    dname = _dtype_name(x.dtype)
    if dname not in _ENT_DTYPE_IDS:
        return False
    if dname != "float32" and (jt.flags.amp_reg & jt.amp_flags.reduce16_no_fp32_acc):
        return False
    C = int(x.shape[-1])
    if C <= 0 or int(x.numel()) <= 0:
        return False
    if not x._storage_is_contiguous():
        if C < 1024:
            return False
        return _resolve_last_dim_read_source(x) is not None
    return C > 4096 and dname != "float16" and _has_live_pending_softmax_for_src(x)


@optional_kernel("nn.logsumexp", "cuda", dtypes=("float16", "bfloat16", "float32"),
                 supports=_supports_logsumexp_cuda)
def _logsumexp_last_strided_cuda(x, dim=-1, keepdim=False):
    layout = _resolve_last_dim_read_source(x)
    if layout is None:
        return None
    read_buf, off, outer_shape, outer_strides, N, C = layout
    compute_dot = C > 4096 and _dtype_name(x.dtype) != "float16" and _has_live_pending_softmax_for_src(x)
    need_grad = (not jt.flags.no_grad) and (not x.is_stop_grad())
    if not need_grad:
        base_shape = tuple(int(d) for d in x.shape[:-1])
        out_shape = base_shape + ((1,) if keepdim else ())
        if compute_dot:
            lse_raw, dot_raw = _launch_lse_dot_fwd(
                read_buf.detach(), off, outer_shape, outer_strides,
                N, C, base_shape, x.dtype, out_mode=2, save_stats=False,
            )
            lse_raw.stop_grad()
            dot_raw.stop_grad()
            _record_lse_companion(
                x, read_buf, off, outer_shape, outer_strides, N, C, dot_raw, None,
            )
            return lse_raw.reshape(out_shape) if keepdim else lse_raw
        lse_raw = _launch_lse_dot_fwd(
            read_buf.detach(), off, outer_shape, outer_strides,
            N, C, out_shape, x.dtype, out_mode=0, save_stats=False,
        )
        lse_raw.stop_grad()
        return lse_raw
    fn = _FusedStridedLogSumExp(
        x_orig=x, read_buf=read_buf, off=off, outer_shape=outer_shape,
        outer_strides=outer_strides, N=N, C=C, keepdim=keepdim, compute_dot=compute_dot,
    )
    ctx = fn._new_call_context()
    out = ctx._run_call(x)
    from jittor.backends.cuda.kernels.indexing.gather_cuda import _collect_weak_saved_version_checks
    ctx._weak_out_ver_checks = _collect_weak_saved_version_checks(out)
    return out


def fused_entropy_from_logits(logits, keepdim=False, sign=1.0, *, ieee_neg_inf=False):
    """1-pass online Shannon entropy ``sign * (-sum(p * log(p), dim=-1))`` on CUDA.

    When ``ieee_neg_inf=False`` (explicit safe entropy), ``-inf`` entries contribute ``0``
    in both forward and gradient-enabled modes (with zero gradient at masked entries).
    When ``ieee_neg_inf=True`` (used by automatic expression fusion), ``-inf`` entries
    (and finite logits whose ``log_softmax`` overflows to ``-inf`` in ``logits.dtype``)
    preserve IEEE ``exp(-inf) * (-inf) = NaN`` semantics.
    """
    if not isinstance(logits, jt.Var) or logits.ndim < 1:
        return None
    dname = _dtype_name(logits.dtype)
    if dname not in _ENT_DTYPE_IDS or logits.placement_backend != 1:
        return None
    C = int(logits.shape[-1])
    if C <= 0 or int(logits.numel()) <= 0:
        return None
    N = int(logits.numel()) // C
    out_sign = float(sign)
    if out_sign not in (1.0, -1.0):
        raise ValueError("fused_entropy_from_logits: sign must be 1.0 or -1.0, got %r" % (sign,))
    if jt.flags.no_grad or logits.is_stop_grad():
        xc = logits if logits._storage_is_contiguous() else logits.contiguous()
        dtype_id = _ENT_DTYPE_IDS[dname]
        threads = 512 if C >= 4096 else 256
        out_shape = tuple(int(d) for d in xc.shape[:-1])
        out = jt.code(
            out_shape,
            xc.dtype,
            [xc],
            data={"N": int(N), "C": int(C), "sign": out_sign},
            cuda_header=_FUSED_ENTROPY_HEADER,
            cuda_src=_fused_entropy_fwd_src(dtype_id, 0, threads, 1 if ieee_neg_inf else 0),
            backend="cuda",
        ).stop_grad()
    else:
        x_f32 = logits if dname == "float32" else logits.cast("float32")
        lp = _BACKEND_SOFTMAX(x_f32, -1, True)
        if lp is None:
            return None
        p = jt.exp(lp)
        if ieee_neg_inf:
            out = (p * lp).sum(-1)
        else:
            safe_lp = jt.where(p > 0, lp, jt.zeros_like(lp))
            out = (p * safe_lp).sum(-1)
        if out_sign > 0.0:
            out = -out
        if dname != "float32":
            out = out.cast(logits.dtype)
    if keepdim:
        out = out.reshape(tuple(int(d) for d in logits.shape[:-1]) + (1,))
    return out


def _peel_noop_same_dtype_cast(var):
    """Peel only strict identity casts (same dtype) so FP16/BF16 rounding semantics stay intact."""
    cur = var
    for _ in range(2):
        if not cur.is_finished and cur._producer_op() == "unary.cast":
            ins = cur._inputs()
            if len(ins) == 1 and _dtype_name(ins[0].dtype) == _dtype_name(cur.dtype):
                cur = ins[0]
                continue
        break
    return cur


def _try_fused_entropy_sum(prod_var, norm_dim, keepdim=False):
    """Fuse ``(exp(log_softmax(x, -1)) * log_softmax(x, -1)).sum(-1)`` into 1-pass entropy."""
    if not _PENDING_LOG_SOFTMAX or norm_dim != prod_var.ndim - 1:
        return None
    ins = prod_var._inputs()
    if len(ins) != 2:
        return None
    lhs, rhs = ins
    for lp_cand, exp_cand in ((lhs, rhs), (rhs, lhs)):
        lp = _peel_noop_same_dtype_cast(lp_cand)
        src = lookup_pending_log_softmax(lp)
        if src is None:
            continue
        if _dtype_name(prod_var.dtype) != _dtype_name(src.dtype):
            continue
        exp_node = _peel_noop_same_dtype_cast(exp_cand)
        if exp_node.is_finished or exp_node._producer_op() != "unary.exp":
            continue
        exp_ins = exp_node._inputs()
        if len(exp_ins) != 1:
            continue
        exp_arg = _peel_noop_same_dtype_cast(exp_ins[0])
        if exp_arg.id != lp.id:
            continue
        # Automatic FP16 fusion skips intermediate FP16 exp() underflow at large vocab
        # (e.g. exp(-18) < FP16 min subnormal), whereas BF16 preserves FP32 exponent range.
        if (src.placement_backend != 1 or not src._storage_is_contiguous()
                or _dtype_name(src.dtype) not in ("float32", "bfloat16")):
            continue
        if _dtype_name(src.dtype) != "float32" and (jt.flags.amp_reg & jt.amp_flags.reduce16_no_fp32_acc):
            continue
        res = fused_entropy_from_logits(src, keepdim=keepdim, sign=-1.0, ieee_neg_inf=True)
        if res is not None:
            if res.dtype != prod_var.dtype:
                res = res.cast(prod_var.dtype)
            return res
    return None


def _try_fused_softmax_dot_sum(prod_var, norm_dim, keepdim=False):
    """Fuse ``(softmax(x, -1) * x).sum(-1)`` into 1-pass strided online kernel (no_grad & training)."""
    if not _PENDING_SOFTMAX or norm_dim != prod_var.ndim - 1:
        return None
    ins = prod_var._inputs()
    if len(ins) != 2:
        return None
    lhs, rhs = ins
    for pd_cand, x_cand in ((lhs, rhs), (rhs, lhs)):
        pd = _peel_noop_same_dtype_cast(pd_cand)
        src, pd_req_grad = _lookup_pending_softmax_with_grad(pd)
        if src is None:
            continue
        x = _peel_noop_same_dtype_cast(x_cand)
        if x.id != src.id:
            continue
        dname = _dtype_name(src.dtype)
        # Decline automatic FP16 fusion: FP16 softmax underflows tail probabilities (e.g. exp(-18)
        # -> 0 in FP16), whereas BF16 shares FP32 8-bit exponent range and matches FP32 fusion.
        if _dtype_name(prod_var.dtype) != dname or dname not in ("float32", "bfloat16"):
            continue
        if src.placement_backend != 1:
            continue
        if dname != "float32" and (jt.flags.amp_reg & jt.amp_flags.reduce16_no_fp32_acc):
            continue
        pd_grad = (not jt.flags.no_grad) and pd_req_grad and (not pd.is_stop_grad())
        src_grad = (not jt.flags.no_grad) and (not src.is_stop_grad())
        if pd_grad != src_grad:
            continue
        need_grad = (not jt.flags.no_grad) and (not prod_var.is_stop_grad()) and pd_grad
        if need_grad:
            import sys
            ag_mod = sys.modules.get("jittor.compat.torch.autograd")
            if ag_mod is not None and ag_mod._backward_create_graph.get() is True:
                continue
            from jittor.backends.cuda.kernels.indexing.gather_cuda import _has_grad_observer
            if _has_grad_observer(pd) or _has_grad_observer(prod_var):
                continue
        comp = _lookup_lse_companion(src, need_stats=need_grad)
        if comp is not None:
            read_buf, off, outer_shape, outer_strides, N, C, dot_raw, stats_raw = comp
        else:
            layout = _resolve_last_dim_read_source(src)
            if layout is None:
                continue
            read_buf, off, outer_shape, outer_strides, N, C = layout
            dot_raw = None
            stats_raw = None
        if not need_grad:
            base_shape = tuple(int(d) for d in src.shape[:-1])
            out_shape = base_shape + ((1,) if keepdim else ())
            if dot_raw is not None:
                res = dot_raw.reshape(out_shape) if keepdim else dot_raw
                res.stop_grad()
            else:
                res = _launch_lse_dot_fwd(
                    read_buf.detach(), off, outer_shape, outer_strides,
                    N, C, out_shape, src.dtype, out_mode=1, save_stats=False,
                )
                res.stop_grad()
            if res.dtype != prod_var.dtype:
                res = res.cast(prod_var.dtype)
            return res
        fn = _FusedStridedSoftmaxDot(
            orig_pd=pd, x_orig=src, orig_u=prod_var, read_buf=read_buf, off=off,
            outer_shape=outer_shape, outer_strides=outer_strides,
            N=N, C=C, keepdim=keepdim,
            precomputed_dot=dot_raw, precomputed_stats=stats_raw,
        )
        res = fn(pd, src, prod_var)
        if res.dtype != prod_var.dtype:
            res = res.cast(prod_var.dtype)
        return res
    return None


# ---------------------------------------------------------------------------
# Fused strided softmax + weighted-sum reduction:
#   sum_k softmax(logits * mul_scale, dim=d)[..., k, ...] * val[..., k, ...]
# Supports val = dense, val = a + b, val = index_select(table, 0, idx),
# and val = index_select(table, 0, idx) + delta (e.g. local vector attention).
# ---------------------------------------------------------------------------

_STRIDED_SOFTMAX_PENDING = {}
_PENDING_ROW_GATHER = {}


def _record_strided_softmax(out, src, norm_dim, mul_scale):
    oid = out.id
    _STRIDED_SOFTMAX_PENDING[oid] = (
        src._saved_storage_version(),
        int(norm_dim),
        float(mul_scale),
        tuple(int(s) for s in out.shape),
    )
    weakref.finalize(out, _STRIDED_SOFTMAX_PENDING.pop, oid, None)


def wrap_index_select(native):
    """Record CUDA row gathers for a possible strided softmax fusion."""
    @wraps(native)
    def index_select_entry(input, dim, indices):
        out = native(input, dim, indices)
        if (jt.flags.no_grad and isinstance(out, jt.Var)
                and isinstance(input, jt.Var) and isinstance(indices, jt.Var)
                and (dim == 0 or dim == -input.ndim)
                and input.ndim == 2 and indices.ndim == 1
                and input.placement_backend == 1 and indices.placement_backend == 1):
            record_pending_row_gather(out, input, indices)
        return out

    index_select_entry._native_index_select = native
    return index_select_entry


def record_pending_row_gather(out, table, indices):
    oid = out.id
    _PENDING_ROW_GATHER[oid] = (
        table._saved_storage_version(),
        indices._saved_storage_version(),
    )
    weakref.finalize(out, _PENDING_ROW_GATHER.pop, oid, None)


def _unwrap_pending_row_gather(v, expected_rows, expected_inner, expected_dtype, device_id):
    if not _PENDING_ROW_GATHER:
        return None
    cur = v
    for _ in range(4):
        if cur.id in _PENDING_ROW_GATHER:
            break
        if not cur.is_finished and cur._producer_op() in ("reshape", "clone"):
            ins = cur._inputs()
            if len(ins) == 1:
                cur = ins[0]
                continue
        break
    entry = _PENDING_ROW_GATHER.get(cur.id)
    if entry is None or cur.is_finished:
        return None
    cur_ins = cur._inputs()
    if len(cur_ins) != 2:
        return None
    tbl, idx = cur_ins
    tbl_ver, idx_ver = entry
    if (tbl._saved_storage_version() != tbl_ver
            or idx._saved_storage_version() != idx_ver):
        return None
    if (tbl.ndim != 2 or int(tbl.shape[1]) != expected_inner
            or tbl.dtype != expected_dtype
            or not tbl._storage_is_contiguous()
            or tbl.placement_backend != 1 or tbl.device_id != device_id):
        return None
    if (idx.ndim != 1 or int(idx.shape[0]) != expected_rows
            or _dtype_name(idx.dtype) not in ("int64", "int32")
            or not idx._storage_is_contiguous()
            or idx.placement_backend != 1 or idx.device_id != device_id):
        return None
    return tbl, idx


_STRIDED_SOFTMAX_SUM_HEADER = r"""
#include <type/fp16_compute.h>

template<int K, bool HasAdd, typename T>
__global__ static void softmax_strided_wsum_dense(
        const T* __restrict__ logits,
        const T* __restrict__ val0,
        const T* __restrict__ val1,
        T* __restrict__ out,
        int64_t outer,
        int64_t inner,
        float mul_scale) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = outer * inner;
    if (idx >= total) return;
    const int64_t o = idx / inner;
    const int64_t c = idx - o * inner;
    const int64_t base = o * (int64_t)K * inner + c;
    float w[K];
    float vmax = -INFINITY;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = float(logits[base + (int64_t)k * inner]) * mul_scale;
        w[k] = v;
        vmax = fmaxf(vmax, v);
    }
    float vsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const float e = expf(w[k] - vmax);
        w[k] = e;
        vsum += e;
    }
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const int64_t off = base + (int64_t)k * inner;
        float vv = float(val0[off]);
        if constexpr (HasAdd) {
            vv += float(val1[off]);
        }
        acc = __fmaf_rn(w[k], vv, acc);
    }
    out[idx] = T(acc / vsum);
}

template<int K, bool HasDelta, typename T, typename IdxT>
__global__ static void softmax_strided_wsum_gather(
        const T* __restrict__ logits,
        const T* __restrict__ table,
        const IdxT* __restrict__ indices,
        const T* __restrict__ delta,
        T* __restrict__ out,
        int64_t outer,
        int64_t inner,
        int64_t num_rows,
        int blocks_per_outer,
        float mul_scale) {
    __shared__ int64_t s_idx[K];
    const int64_t o = (int64_t)blockIdx.x / blocks_per_outer;
    if (o >= outer) return;
    if (threadIdx.x < K) {
        int64_t r = (int64_t)indices[o * K + threadIdx.x];
        if (r < 0) r += num_rows;
        s_idx[threadIdx.x] = (r >= 0 && r < num_rows) ? r : -1;
    }
    __syncthreads();
    const int64_t tile = (int64_t)blockIdx.x - o * blocks_per_outer;
    const int64_t c = tile * blockDim.x + threadIdx.x;
    if (c >= inner) return;
    const int64_t base = o * (int64_t)K * inner + c;
    float w[K];
    float vmax = -INFINITY;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = float(logits[base + (int64_t)k * inner]) * mul_scale;
        w[k] = v;
        vmax = fmaxf(vmax, v);
    }
    float vsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const float e = expf(w[k] - vmax);
        w[k] = e;
        vsum += e;
    }
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const int64_t r = s_idx[k];
        float vv = (r >= 0) ? float(table[r * inner + c]) : 0.0f;
        if constexpr (HasDelta) {
            vv += float(delta[base + (int64_t)k * inner]);
        }
        acc = __fmaf_rn(w[k], vv, acc);
    }
    out[o * inner + c] = T(acc / vsum);
}
"""


@lru_cache(maxsize=128)
def _strided_softmax_sum_src(k_len, mode):
    if mode == "dense":
        return f"""
        const int64_t outer = (int64_t)data.at("outer");
        const int64_t inner = (int64_t)data.at("inner");
        const float mul_scale = (float)data.at("scale");
        const int64_t total = outer * inner;
        if (total > 0) {{
            const int blocks = (int)((total + 255) / 256);
            softmax_strided_wsum_dense<{k_len}, false, in0_type><<<blocks, 256>>>(
                in0_p, in1_p, static_cast<const in0_type*>(nullptr), out0_p, outer, inner, mul_scale);
            CHECK(0 == cudaGetLastError());
        }}
        """
    if mode == "add":
        return f"""
        const int64_t outer = (int64_t)data.at("outer");
        const int64_t inner = (int64_t)data.at("inner");
        const float mul_scale = (float)data.at("scale");
        const int64_t total = outer * inner;
        if (total > 0) {{
            const int blocks = (int)((total + 255) / 256);
            softmax_strided_wsum_dense<{k_len}, true, in0_type><<<blocks, 256>>>(
                in0_p, in1_p, in2_p, out0_p, outer, inner, mul_scale);
            CHECK(0 == cudaGetLastError());
        }}
        """
    has_delta = "true" if mode == "gather_add" else "false"
    delta_arg = "in3_p" if mode == "gather_add" else "static_cast<const in0_type*>(nullptr)"
    return f"""
    const int64_t outer = (int64_t)data.at("outer");
    const int64_t inner = (int64_t)data.at("inner");
    const int64_t num_rows = (int64_t)in1->shape[0];
    const float mul_scale = (float)data.at("scale");
    if (outer > 0 && inner > 0) {{
        const int threads = (inner <= 128) ? 128 : 256;
        const int blocks_per_outer = (int)((inner + threads - 1) / threads);
        const int blocks = (int)(outer * blocks_per_outer);
        softmax_strided_wsum_gather<{k_len}, {has_delta}, in0_type, in2_type><<<blocks, threads>>>(
            in0_p, in1_p, in2_p, {delta_arg}, out0_p,
            outer, inner, num_rows, blocks_per_outer, mul_scale);
        CHECK(0 == cudaGetLastError());
    }}
    """


def try_fused_strided_softmax_sum(prod_var, norm_dim, keepdim=False):
    """Fuse vocab softmax*x, log_softmax entropy, or strided softmax*val reductions on CUDA."""
    if (not (_PENDING_SOFTMAX or _PENDING_LOG_SOFTMAX or _STRIDED_SOFTMAX_PENDING)
            or prod_var.is_finished or prod_var._producer_op() != "binary.multiply"):
        return None
    fused_dot = _try_fused_softmax_dot_sum(prod_var, norm_dim, keepdim=keepdim)
    if fused_dot is not None:
        return fused_dot
    if not jt.flags.no_grad:
        return None
    fused_ent = _try_fused_entropy_sum(prod_var, norm_dim, keepdim=keepdim)
    if fused_ent is not None:
        return fused_ent
    if not _STRIDED_SOFTMAX_PENDING:
        return None
    ins = prod_var._inputs()
    if len(ins) != 2:
        return None
    lhs, rhs = ins
    w = lhs
    val = rhs
    entry = _STRIDED_SOFTMAX_PENDING.get(lhs.id)
    if entry is None:
        w = rhs
        val = lhs
        entry = _STRIDED_SOFTMAX_PENDING.get(rhs.id)
    if entry is None or w.is_finished:
        return None
    w_ins = w._inputs()
    if len(w_ins) != 1:
        return None
    src = w_ins[0]
    src_ver, sm_dim, mul_scale, sm_shape = entry
    if sm_dim != norm_dim or tuple(int(s) for s in prod_var.shape) != sm_shape:
        return None
    if tuple(int(s) for s in val.shape) != sm_shape or val.dtype != prod_var.dtype:
        return None
    if (src._saved_storage_version() != src_ver
            or src.dtype != prod_var.dtype or not src._storage_is_contiguous()
            or src.placement_backend != 1 or val.placement_backend != 1
            or src.device_id != val.device_id):
        return None
    dname = _dtype_name(src.dtype)
    if dname not in ("float32", "float16", "bfloat16"):
        return None
    if dname != "float32" and (jt.flags.amp_reg & jt.amp_flags.reduce16_no_fp32_acc):
        return None

    k_len = sm_shape[norm_dim]
    outer = 1
    for s in sm_shape[:norm_dim]:
        outer *= s
    inner = 1
    for s in sm_shape[norm_dim + 1:]:
        inner *= s
    if not (1 <= k_len <= 32) or inner <= 1 or outer <= 0 or outer * k_len * inner > 2147483647:
        return None

    out_shape = sm_shape[:norm_dim] + ((1,) if keepdim else ()) + sm_shape[norm_dim + 1:]
    data = {"outer": int(outer), "inner": int(inner), "scale": float(mul_scale)}
    device_id = src.device_id

    if not val.is_finished and val._producer_op() == "binary.add":
        add_ins = val._inputs()
        if (len(add_ins) == 2
                and tuple(int(s) for s in add_ins[0].shape) == sm_shape
                and tuple(int(s) for s in add_ins[1].shape) == sm_shape
                and add_ins[0].dtype == src.dtype and add_ins[1].dtype == src.dtype
                and add_ins[0].placement_backend == 1 and add_ins[1].placement_backend == 1
                and add_ins[0].device_id == device_id and add_ins[1].device_id == device_id):
            a0, a1 = add_ins
            g0 = _unwrap_pending_row_gather(a0, outer * k_len, inner, src.dtype, device_id)
            if g0 is not None and a1._storage_is_contiguous():
                tbl, idx = g0
                return jt.code(
                    out_shape, src.dtype, [src, tbl, idx, a1],
                    data=data, cuda_header=_STRIDED_SOFTMAX_SUM_HEADER,
                    cuda_src=_strided_softmax_sum_src(k_len, "gather_add"),
                    backend="cuda",
                ).stop_grad()
            g1 = _unwrap_pending_row_gather(a1, outer * k_len, inner, src.dtype, device_id)
            if g1 is not None and a0._storage_is_contiguous():
                tbl, idx = g1
                return jt.code(
                    out_shape, src.dtype, [src, tbl, idx, a0],
                    data=data, cuda_header=_STRIDED_SOFTMAX_SUM_HEADER,
                    cuda_src=_strided_softmax_sum_src(k_len, "gather_add"),
                    backend="cuda",
                ).stop_grad()
            if a0._storage_is_contiguous() and a1._storage_is_contiguous():
                return jt.code(
                    out_shape, src.dtype, [src, a0, a1],
                    data=data, cuda_header=_STRIDED_SOFTMAX_SUM_HEADER,
                    cuda_src=_strided_softmax_sum_src(k_len, "add"),
                    backend="cuda",
                ).stop_grad()

    g = _unwrap_pending_row_gather(val, outer * k_len, inner, src.dtype, device_id)
    if g is not None:
        tbl, idx = g
        return jt.code(
            out_shape, src.dtype, [src, tbl, idx],
            data=data, cuda_header=_STRIDED_SOFTMAX_SUM_HEADER,
            cuda_src=_strided_softmax_sum_src(k_len, "gather"),
            backend="cuda",
        ).stop_grad()

    if val._storage_is_contiguous():
        return jt.code(
            out_shape, src.dtype, [src, val],
            data=data, cuda_header=_STRIDED_SOFTMAX_SUM_HEADER,
            cuda_src=_strided_softmax_sum_src(k_len, "dense"),
            backend="cuda",
        ).stop_grad()
    return None


# ---------------------------------------------------------------------------
# Fused vectorized broadcast-subtract + row-gather + add:
#   out[o, k, c] = (q[o, 0, c] - k_table[idx[o, k], c]) + delta[o, k, c]
# Avoids 32-bit integer divisions and scalar gather loops in local attention.
# ---------------------------------------------------------------------------

_BCAST_SUB_GATHER_ADD_HEADER = r"""
template<int K, typename IdxT>
__global__ static void bcast_sub_gather_add_f32_vec4(
        const float* __restrict__ q,
        const float* __restrict__ k_table,
        const IdxT* __restrict__ indices,
        const float* __restrict__ delta,
        float* __restrict__ out,
        int64_t outer,
        int64_t inner4,
        int64_t num_rows,
        int warps_per_outer) {
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = ((int64_t)blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t o = warp_id / warps_per_outer;
    if (o >= outer) return;
    const int64_t w_tile = warp_id - o * warps_per_outer;
    const int64_t c4 = w_tile * 32 + lane;

    int64_t my_idx = -1;
    if (lane < K) {
        int64_t r = (int64_t)indices[o * K + lane];
        if (r < 0) r += num_rows;
        my_idx = (r >= 0 && r < num_rows) ? r : -1;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q);
    const float4* k4 = reinterpret_cast<const float4*>(k_table);
    const float4* d4 = reinterpret_cast<const float4*>(delta);
    float4* o4 = reinterpret_cast<float4*>(out);

    const bool valid = c4 < inner4;
    const float4 qv = valid ? __ldg(q4 + o * inner4 + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int64_t base = o * (int64_t)K * inner4 + c4;

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const int64_t r = __shfl_sync(0xffffffffu, my_idx, k);
        if (valid) {
            const float4 kv = (r >= 0) ? __ldg(k4 + r * inner4 + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 dv = d4[base + (int64_t)k * inner4];
            o4[base + (int64_t)k * inner4] = make_float4(
                (qv.x - kv.x) + dv.x,
                (qv.y - kv.y) + dv.y,
                (qv.z - kv.z) + dv.z,
                (qv.w - kv.w) + dv.w);
        }
    }
}

template<int K, typename IdxT>
__global__ static void bcast_sub_gather_add_f32_scalar(
        const float* __restrict__ q,
        const float* __restrict__ k_table,
        const IdxT* __restrict__ indices,
        const float* __restrict__ delta,
        float* __restrict__ out,
        int64_t outer,
        int64_t inner,
        int64_t num_rows) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = outer * inner;
    if (idx >= total) return;
    const int64_t o = idx / inner;
    const int64_t c = idx - o * inner;
    const float qv = q[idx];
    const int64_t base = o * (int64_t)K * inner + c;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        int64_t r = (int64_t)indices[o * K + k];
        if (r < 0) r += num_rows;
        const float kv = (r >= 0 && r < num_rows) ? k_table[r * inner + c] : 0.0f;
        out[base + (int64_t)k * inner] = (qv - kv) + delta[base + (int64_t)k * inner];
    }
}
"""


@lru_cache(maxsize=32)
def _bcast_sub_gather_add_src(k_len):
    return f"""
    const int64_t outer = (int64_t)data.at("outer");
    const int64_t inner = (int64_t)data.at("inner");
    const int64_t num_rows = (int64_t)in1->shape[0];
    if (outer > 0 && inner > 0) {{
        const uintptr_t align = (uintptr_t)in0_p | (uintptr_t)in1_p | (uintptr_t)in3_p | (uintptr_t)out0_p;
        if ((inner & 3) == 0 && (align & 15) == 0) {{
            const int64_t inner4 = inner >> 2;
            const int warps_per_outer = (int)((inner4 + 31) / 32);
            const int64_t total_warps = outer * warps_per_outer;
            const int blocks = (int)((total_warps + 3) / 4);
            bcast_sub_gather_add_f32_vec4<{k_len}, in2_type><<<blocks, 128>>>(
                in0_p, in1_p, in2_p, in3_p, out0_p,
                outer, inner4, num_rows, warps_per_outer);
        }} else {{
            const int blocks = (int)((outer * inner + 255) / 256);
            bcast_sub_gather_add_f32_scalar<{k_len}, in2_type><<<blocks, 256>>>(
                in0_p, in1_p, in2_p, in3_p, out0_p,
                outer, inner, num_rows);
        }}
        CHECK(0 == cudaGetLastError());
    }}
    """


def _unwrap_bcast_axis_m2(v, out_shape, expected_dtype, device_id):
    """Unwrap ``broadcast_to`` / ``reshape`` / ``clone`` of ``(outer..., 1, C)``."""
    cur = v
    outer_shape = out_shape[:-2]
    k_len = out_shape[-2]
    inner = out_shape[-1]
    target_src = outer_shape + (1, inner)
    full_shape = outer_shape + (k_len, inner)
    for _ in range(5):
        s = tuple(int(d) for d in cur.shape)
        if (cur.dtype == expected_dtype and cur.placement_backend == 1
                and cur.device_id == device_id and cur._storage_is_contiguous()):
            if s == target_src:
                return cur
        if cur.is_finished:
            break
        op = cur._producer_op()
        if op not in ("broadcast_to", "reshape", "clone"):
            break
        ins = cur._inputs()
        if len(ins) != 1:
            break
        nxt = ins[0]
        ns = tuple(int(d) for d in nxt.shape)
        if op == "broadcast_to":
            # Only unwrap a broadcast that expands axis -2 from 1 -> k_len
            # while preserving the exact outer_shape and inner dims.
            if s != full_shape or ns != target_src:
                break
        elif op == "reshape":
            # Never cross a reshape that reinterprets outer vs k_len axes.
            if s != target_src or ns != target_src:
                break
        cur = nxt
    return None


def try_fused_bcast_sub_gather_add(value):
    """Fuse ``(q - gather(k_table, idx)) + delta`` into one vec4 warp kernel on FP32 CUDA."""
    if (not _PENDING_ROW_GATHER or not jt.flags.no_grad
            or value.is_finished or value._producer_op() != "binary.add"
            or value.ndim < 3 or _dtype_name(value.dtype) != "float32"
            or value.placement_backend != 1):
        return None
    out_shape = tuple(int(d) for d in value.shape)
    k_len = out_shape[-2]
    inner = out_shape[-1]
    if not (1 <= k_len <= 32) or inner < 16 or (inner & 3) != 0:
        return None
    outer = 1
    for d in out_shape[:-2]:
        outer *= d
    if outer <= 0 or outer * k_len * inner > 2147483647:
        return None
    add_ins = value._inputs()
    if len(add_ins) != 2:
        return None
    sub_var, delta = add_ins
    if sub_var.is_finished or sub_var._producer_op() != "binary.subtract":
        sub_var, delta = delta, sub_var
        if sub_var.is_finished or sub_var._producer_op() != "binary.subtract":
            return None
    device_id = value.device_id
    if (tuple(int(d) for d in delta.shape) != out_shape
            or delta.dtype != value.dtype
            or delta.placement_backend != 1 or delta.device_id != device_id
            or not delta._storage_is_contiguous()):
        return None
    sub_ins = sub_var._inputs()
    if len(sub_ins) != 2:
        return None
    q_cand, k_cand = sub_ins
    q_base = _unwrap_bcast_axis_m2(q_cand, out_shape, value.dtype, device_id)
    if q_base is None:
        return None
    g = _unwrap_pending_row_gather(k_cand, outer * k_len, inner, value.dtype, device_id)
    if g is None:
        return None
    k_tbl, flat_idx = g
    return jt.code(
        out_shape, value.dtype, [q_base, k_tbl, flat_idx, delta],
        data={"outer": int(outer), "inner": int(inner)},
        cuda_header=_BCAST_SUB_GATHER_ADD_HEADER,
        cuda_src=_bcast_sub_gather_add_src(k_len),
        backend="cuda",
    ).stop_grad()
