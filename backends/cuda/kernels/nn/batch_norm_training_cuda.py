"""CUDA fast path for 4-D affine batch normalization, training and eval.

Every kernel here is one of two shapes. A *reduction* over one channel's
``N * H * W`` elements runs on a grid of (channel, segment) blocks, each
segment folding its part into a partial result that a one-thread-per-channel
*finish* kernel combines. The *elementwise* part -- applying the per-channel
affine map -- runs on a grid over the whole tensor.

It used to be one block per channel doing all three: a block's threads walked
every element of the channel, three times forward and twice backward. Early
ResNet-50 layers have 64 channels, which is 64 blocks on a 128-SM card, each
streaming 800 K elements through 1024 threads; the two kernels were 27 ms of a
96 ms training step on a 4090, against PyTorch's 74 ms for the whole step.
"""

from functools import lru_cache, reduce
import math
import operator

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.backend_libraries import library_resource
from jittor._runtime.dispatch import optional_kernel
from jittor.nn.functional.activation import offer_activation
from jittor.nn.functional._layout import channels_last_source, channels_last_view, take_channels_last
from .higher_order import requested_by_torch_autograd

#: Blocks a reduction aims for: a few per SM on current parts. More segments
#: add partial results to combine; fewer leave SMs idle on narrow layers.
_TARGET_BLOCKS = 1024
_THREADS = 256
#: A segment is never shorter than this many elements per thread, so a wide
#: layer is not cut into segments that do nothing but write a partial.
_MIN_PER_THREAD = 8

_PAIR = """
struct JtBnPair { float a, b; };
struct JtBnPairSum {
    __device__ JtBnPair operator()(const JtBnPair& x, const JtBnPair& y) const {
        return {x.a + y.a, x.b + y.b};
    }
};
"""

_WELFORD = """
struct JtBnWelford { float n, mean, m2; };
struct JtBnWelfordSum {
    __device__ JtBnWelford operator()(const JtBnWelford& a,
                                      const JtBnWelford& b) const {
        float n = a.n + b.n;
        if (n == 0.0f) return a;
        float delta = b.mean - a.mean;
        float wb = b.n / n;
        return {n, a.mean + delta * wb, a.m2 + b.m2 + delta * delta * a.n * wb};
    }
};
"""


def _segments(channels, count):
    wanted = -(-_TARGET_BLOCKS // channels)
    most = max(1, count // (_THREADS * _MIN_PER_THREAD))
    segments = max(1, min(wanted, most))
    # A whole number of float4s, so that the vector reductions cut the same
    # segments; `count` is a multiple of four whenever they run.
    per_segment = -(-count // segments)
    per_segment += -per_segment % 4
    return segments, per_segment


def _header(*structs):
    return f"#include <{library_resource('cub', 'home')}cub/cub.cuh>\n" + "".join(structs)


def _channel_loop(channels, spatial, count, per_segment, body, width=1):
    """A block's walk over its segment of one channel; `body` sees `index`.

    With `width` 4 the walk is in float4s -- `index` counts them -- which needs
    a plane that is a multiple of four; `count` and `per_segment` stay in
    elements. The position within the plane is carried from one step to the
    next rather than divided out of the item number: a 64-bit division per
    element held the reductions to 700 GB/s where the elementwise passes over
    the same tensor run at 930.
    """
    plane = spatial // width
    step_samples, step_offset = divmod(_THREADS, plane)
    return f"""
    int channel = blockIdx.x;
    long long begin = (long long)blockIdx.y * {per_segment // width};
    long long end = begin + {per_segment // width};
    if (end > {count // width}) end = {count // width};
    long long item = begin + threadIdx.x;
    long long sample = item / {plane};
    long long offset = item - sample * {plane};
    #pragma unroll 4
    for (; item < end; item += {_THREADS}) {{
        long long index = (sample * {channels} + channel) * {plane} + offset;
        {body}
        sample += {step_samples};
        offset += {step_offset};
        if (offset >= {plane}) {{ offset -= {plane}; sample++; }}
    }}
    """


def _elementwise(name, args, scalar_body, vector_body, total, spatial, channels,
                 vector):
    """Elementwise kernels over the tensor; a body sees the item `i` and its
    channel `c`.

    `name` runs one element per item. With `vector` = 4 there is also
    `name`_v4, whose item is four consecutive elements of one channel's plane
    loaded and stored as one float4 -- usable when the plane is a multiple of
    four and every pointer is 16-byte aligned, which `_launch` checks.
    """
    def kernel(kernel_name, body, width):
        items = total // width
        idx_t = "int" if items < (1 << 31) else "long long"
        plane = spatial // width
        return f"""
    __global__ static void {kernel_name}({args}) {{
        {idx_t} stride = ({idx_t})gridDim.x * blockDim.x;
        for ({idx_t} i = ({idx_t})blockIdx.x * blockDim.x + threadIdx.x;
                i < ({idx_t}){items}; i += stride) {{
            int c = (int)((i / {plane}) % {channels});
            {body}
        }}
    }}
    """
    source = kernel(name, scalar_body, 1)
    if vector == 4:
        source += kernel(name + "_v4", vector_body, 4)
    return source


def _launch(name, args, pointers, total, vector):
    def blocks(items):
        return max(1, min(-(-items // _THREADS), 65535 * 8))
    scalar = f"{name}<<<{blocks(total)}, {_THREADS}>>>({args});"
    if vector != 4:
        return scalar + "\n"
    aligned = " | ".join(f"(size_t){p}" for p in pointers)
    return (f"if ((({aligned}) & 15) == 0) "
            f"{name}_v4<<<{blocks(total // 4)}, {_THREADS}>>>({args});\n"
            f"else {scalar}\n")


def _vector(dtype, spatial):
    # By the runtime's own dtype name: the torch frontend spells it
    # "torch.float32", which silently kept every call on the scalar kernels.
    return 4 if spatial % 4 == 0 and dtype == "float32" else 1


def _per_channel(channels):
    """Launch bounds of a one-thread-per-channel kernel."""
    return f"{-(-channels // _THREADS)}, {_THREADS}"


#: What the training batch norm can apply to its output in the same pass, as
#: (forward of z, gradient given the output's gradient gs and z).
_ACTIVATIONS = {
    "": ("return z;", "return gs;"),
    "relu": ("return z > 0.0f ? z : 0.0f;", "return z > 0.0f ? gs : 0.0f;"),
    "hardswish": (
        "if (::isnan(z)) return z; if (z <= -3.0f) return 0.0f; if (z >= 3.0f) return z; return z * (z + 3.0f) * (1.0f / 6.0f);",
        "if (z <= -3.0f) return 0.0f; if (z >= 3.0f) return gs; return gs * ((2.0f * z + 3.0f) * (1.0f / 6.0f));",
    ),
}


def _running_stats_code(count, stats_mode, mean_expr, out_base):
    """Build parameter list, call arguments, and per-channel update snippet for
    fusing running_mean / running_var / num_batches_tracked updates into the
    statistics finish kernel."""
    if stats_mode is None:
        return "", "", ""
    momentum_key, _nbt_shape, nbt_dtype = stats_mode
    has_nbt = nbt_dtype is not None
    bessel = float(count) / float(count - 1)
    if has_nbt:
        out_nbt_type = f"out{out_base + 2}_type"
        params = (
            ", const float* __restrict__ old_rm, const float* __restrict__ old_rv, "
            f"const in5_type* __restrict__ old_nbt, float* __restrict__ new_rm, "
            f"float* __restrict__ new_rv, {out_nbt_type}* __restrict__ new_nbt"
        )
        call_args = (
            f", in3_p, in4_p, in5_p, out{out_base}_p, out{out_base + 1}_p, out{out_base + 2}_p"
        )
        mom_expr = (
            "1.0f / static_cast<float>(old_nbt[0] + 1)"
            if momentum_key is None else f"static_cast<float>({momentum_key!r})"
        )
        nbt_stmt = "if (c == 0) new_nbt[0] = old_nbt[0] + 1;"
    else:
        params = (
            ", const float* __restrict__ old_rm, const float* __restrict__ old_rv, "
            "float* __restrict__ new_rm, float* __restrict__ new_rv"
        )
        call_args = f", in3_p, in4_p, out{out_base}_p, out{out_base + 1}_p"
        mom_expr = f"static_cast<float>({momentum_key!r})"
        nbt_stmt = ""
    body = f"""
                        float _mom = {mom_expr};
                        float _old_rm = old_rm[c];
                        float _old_rv = old_rv[c];
                        float _uvar = variance * static_cast<float>({bessel!r});
                        new_rm[c] = _old_rm + ({mean_expr} - _old_rm) * _mom;
                        new_rv[c] = _old_rv + (_uvar - _old_rv) * _mom;
                        {nbt_stmt}"""
    return params, call_args, body


_BN_SKIP_REBIND_KEYS = jt.Function._SKIP_REBIND_KEYS | frozenset((
    "_running_inputs", "updated_running", "all_statistics", "output", "stats_given", "_eps",
))


def _running_stats_mode(x, c, count, running_stats, *, x_is_fp32=False):
    """Return ``(stats_mode, running_inputs)`` when running buffers can be
    updated directly inside the statistics finish kernel, else ``(None, ())``."""
    if running_stats is None or count <= 1:
        return None, ()
    running_mean, running_var, momentum, num_batches_tracked = running_stats
    if (not isinstance(running_mean, jt.Var) or not isinstance(running_var, jt.Var)
            or running_mean is running_var):
        return None, ()
    xdt = x.dtype if x_is_fp32 else None
    if (running_mean.ndim != 1 or running_var.ndim != 1
            or running_mean.numel() != c or running_var.numel() != c
            or (running_mean.dtype is not xdt and _dtype_name(running_mean.dtype) != "float32")
            or (running_var.dtype is not xdt and _dtype_name(running_var.dtype) != "float32")
            or not running_mean._storage_is_contiguous()
            or not running_var._storage_is_contiguous()
            or running_mean._storage_offset() or running_var._storage_offset()
            or not running_mean.is_stop_grad() or not running_var.is_stop_grad()):
        return None, ()
    x_backend = x.placement_backend
    if (running_mean.placement_backend != x_backend
            or running_var.placement_backend != x_backend):
        return None, ()
    if momentum is None:
        momentum_key = None
    elif isinstance(momentum, (int, float)) and not isinstance(momentum, bool):
        momentum_key = float(momentum)
        if not math.isfinite(momentum_key):
            return None, ()
    else:
        return None, ()
    if num_batches_tracked is None:
        if momentum_key is None:
            return None, ()
        return (momentum_key, None, None), (running_mean, running_var)
    if (not isinstance(num_batches_tracked, jt.Var)
            or num_batches_tracked.numel() != 1
            or num_batches_tracked.ndim > 1
            or not num_batches_tracked._storage_is_contiguous()
            or num_batches_tracked._storage_offset()
            or not num_batches_tracked.is_stop_grad()
            or num_batches_tracked.placement_backend != x_backend):
        return None, ()
    nbt_dtype = _dtype_name(num_batches_tracked.dtype)
    if nbt_dtype not in ("int64", "int32"):
        return None, ()
    nbt_shape = tuple(int(d) for d in num_batches_tracked.shape)
    return (momentum_key, nbt_shape, nbt_dtype), (running_mean, running_var, num_batches_tracked)


@lru_cache(maxsize=128)
def _batch_norm_cuda_cls(batch, channels, spatial, eps, vector, act="", residual=False,
                         stats_mode=None):
    """The training batch norm, applying ``act`` to its output -- or, with
    ``residual``, to its output plus a residual input of the same shape.

    With a residual the activation's gradient is taken from the output, which
    is kept (it is the block's output, which the next layer keeps anyway), and
    the backward kernels see that gradient already applied; relu is the one
    activation whose gradient the output determines.
    """
    count = batch * spatial
    total = count * channels
    segments, per_segment = _segments(channels, count)
    forward_act, grad_act = _ACTIVATIONS[act]
    if residual:
        assert act == "relu", act
        grad_act = _ACTIVATIONS[""][1]
    # Center before scaling. Expanding the affine around zero can lose
    # the learned bias or change the sign at a ReLU threshold.
    header = _header(_WELFORD, _PAIR) + f"""
    __device__ __forceinline__ float jt_bn_act(float z) {{ {forward_act} }}
    __device__ __forceinline__ float jt_bn_act_grad(float gs, float z) {{ {grad_act} }}
    """
    parts = segments * channels
    apply_v4 = """
        float4 v = reinterpret_cast<const float4*>(x)[i];
        float k = coef[c], b = coef[%d + c], m = coef[%d + c];
        reinterpret_cast<float4*>(y)[i] = make_float4(
            jt_bn_act((v.x - m) * k + b), jt_bn_act((v.y - m) * k + b),
            jt_bn_act((v.z - m) * k + b), jt_bn_act((v.w - m) * k + b));
    """ % (channels, 2 * channels)
    apply_body = """
        y[i] = out0_type(jt_bn_act((static_cast<float>(x[i]) - coef[%d + c]) * coef[c] + coef[%d + c]));
    """ % (2 * channels, channels)
    residual_v4 = """
        float4 v = reinterpret_cast<const float4*>(x)[i];
        float4 s = reinterpret_cast<const float4*>(r)[i];
        float k = coef[c], b = coef[%d + c], m = coef[%d + c];
        reinterpret_cast<float4*>(y)[i] = make_float4(
            jt_bn_act((v.x - m) * k + b + s.x), jt_bn_act((v.y - m) * k + b + s.y),
            jt_bn_act((v.z - m) * k + b + s.z), jt_bn_act((v.w - m) * k + b + s.w));
    """ % (channels, 2 * channels)
    residual_body = """
        y[i] = out0_type(jt_bn_act((static_cast<float>(x[i]) - coef[%d + c]) * coef[c] + coef[%d + c]
                                   + static_cast<float>(r[i])));
    """ % (2 * channels, channels)
    # The backward takes the gradient through the activation from the value it
    # had, recomputed from x and the forward's coefficients (`fcoef`).
    grad_v4 = """
        float4 gs = reinterpret_cast<const float4*>(grad_y)[i];
        float4 v = reinterpret_cast<const float4*>(x)[i];
        float fk = fcoef[c], fb = fcoef[%d + c], m = fcoef[%d + c];
        float4 g = make_float4(
            jt_bn_act_grad(gs.x, (v.x - m) * fk + fb), jt_bn_act_grad(gs.y, (v.y - m) * fk + fb),
            jt_bn_act_grad(gs.z, (v.z - m) * fk + fb), jt_bn_act_grad(gs.w, (v.w - m) * fk + fb));
        float k1 = coef[c], k2 = coef[%d + c], k3 = coef[%d + c];
        reinterpret_cast<float4*>(grad_x)[i] = make_float4(
            k1 * g.x + k2 * v.x + k3, k1 * g.y + k2 * v.y + k3,
            k1 * g.z + k2 * v.z + k3, k1 * g.w + k2 * v.w + k3);
    """ % (channels, 2 * channels, channels, 2 * channels)
    grad_body = """
        float v = static_cast<float>(x[i]);
        float g = jt_bn_act_grad(static_cast<float>(grad_y[i]), (v - fcoef[%d + c]) * fcoef[c] + fcoef[%d + c]);
        grad_x[i] = out0_type(coef[c] * g + coef[%d + c] * v + coef[%d + c]);
    """ % (2 * channels, channels, channels, 2 * channels)

    statistics_launch = f"batch_norm_statistics<<<dim3({channels}, {segments}), {_THREADS}>>>(in0_p, out3_p);"
    statistics_v4 = ""
    sums_launch = (f"batch_norm_backward_sums<<<dim3({channels}, {segments}), {_THREADS}>>>("
                   "in0_p, in1_p, in2_p, in5_p, out3_p);")
    sums_v4 = ""
    if vector == 4:
        # Four elements a step: each group of four is folded into the
        # running Welford state at once, one reciprocal per four elements.
        statistics_body = """
            float4 v = x[index];
            float m4 = (v.x + v.y + v.z + v.w) * 0.25f;
            float d0 = v.x - m4, d1 = v.y - m4, d2 = v.z - m4, d3 = v.w - m4;
            float n = local.n + 4.0f;
            float delta = m4 - local.mean;
            float w = 4.0f * __frcp_rn(n);
            local.mean += delta * w;
            local.m2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                + delta * delta * local.n * w;
            local.n = n;
        """
        statistics_v4 = f"""
            __global__ static void batch_norm_statistics_v4(
                    const float4* x, float* partial) {{
                typedef cub::BlockReduce<JtBnWelford, {_THREADS}> BlockReduce;
                __shared__ typename BlockReduce::TempStorage storage;
                JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                {_channel_loop(channels, spatial, count, per_segment, statistics_body, 4)}
                JtBnWelford total = BlockReduce(storage).Reduce(local, JtBnWelfordSum());
                if (threadIdx.x == 0) {{
                    int slot = blockIdx.y * {channels} + channel;
                    partial[slot] = total.n;
                    partial[{parts} + slot] = total.mean;
                    partial[{2 * parts} + slot] = total.m2;
                }}
            }}
        """
        statistics_launch = (
            f"if (((size_t)in0_p & 15) == 0) batch_norm_statistics_v4<<<dim3({channels}, "
            f"{segments}), {_THREADS}>>>((const float4*)in0_p, out3_p);\n"
            f"else {statistics_launch}")
        sums_body = """
            float4 v = x[index], g = grad_y[index];
            float d0 = jt_bn_act_grad(g.x, (v.x - center) * fk + fb);
            float d1 = jt_bn_act_grad(g.y, (v.y - center) * fk + fb);
            float d2 = jt_bn_act_grad(g.z, (v.z - center) * fk + fb);
            float d3 = jt_bn_act_grad(g.w, (v.w - center) * fk + fb);
            local.a += (d0 + d1) + (d2 + d3);
            local.b += (d0 * (v.x - center) + d1 * (v.y - center))
                + (d2 * (v.z - center) + d3 * (v.w - center));
        """
        sums_v4 = f"""
                __global__ static void batch_norm_backward_sums_v4(
                        const float4* grad_y, const float4* x,
                        const float* mean, const float* fcoef, float* partial) {{
                    typedef cub::BlockReduce<JtBnPair, {_THREADS}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    float center = mean[blockIdx.x];
                    float fk = fcoef[blockIdx.x], fb = fcoef[{channels} + blockIdx.x];
                    JtBnPair local{{0.0f, 0.0f}};
                    {_channel_loop(channels, spatial, count, per_segment, sums_body, 4)}
                    JtBnPair total = BlockReduce(storage).Reduce(local, JtBnPairSum());
                    if (threadIdx.x == 0) {{
                        int slot = blockIdx.y * {channels} + channel;
                        partial[slot] = total.a;
                        partial[{parts} + slot] = total.b;
                    }}
                }}
        """
        sums_launch = (
            f"if ((((size_t)in0_p | (size_t)in1_p) & 15) == 0) batch_norm_backward_sums_v4"
            f"<<<dim3({channels}, {segments}), {_THREADS}>>>((const float4*)in0_p, "
            f"(const float4*)in1_p, in2_p, in5_p, out3_p);\n"
            f"else {sums_launch}")

    use_l2_single = (channels >= 32 and count <= 1_000_000 and total < (1 << 31))
    use_single_stats = use_l2_single and (channels >= 128 or count <= 250_000)

    def _l2_loop(threads, width, body, pre=""):
        plane = spatial // width
        items = count // width
        step_n, step_off = divmod(threads, plane)
        return f"""
                {{
                int item = threadIdx.x;
                int sample = item / {plane};
                int offset = item - sample * {plane};
                {pre}
                #pragma unroll 4
                for (; item < {items}; item += {threads}) {{
                    int index = (sample * {channels} + c) * {plane} + offset;
                    {body}
                    sample += {step_n};
                    offset += {step_off};
                    if (offset >= {plane}) {{ offset -= {plane}; sample++; }}
                }}
                }}
        """

    # jt.code caches CUDA sources by Python object identity. Build the
    # selected kernels once per specialization, including launch strings.
    coef_shape = (3 * channels,)
    stats_shapes = ((channels,),) * 3
    stats_dtypes = ("float32",) * 3
    if use_single_stats:
        rs_params, rs_args, rs_body = _running_stats_code(count, stats_mode, "tot.mean", 4)
        st_threads = 512 if (count // vector) >= 8192 else 256
        st_v4 = ""
        st_launch = (
            f"batch_norm_statistics_single<<<{channels}, {st_threads}>>>("
            f"in0_p, in1_p, in2_p, out0_p, out1_p, out2_p, out3_p{rs_args});")
        if vector == 4:
            st_v4 = f"""
                __global__ static void __launch_bounds__({st_threads}) batch_norm_statistics_single_v4(
                        const float4* __restrict__ x, const in1_type* __restrict__ weight,
                        const in2_type* __restrict__ bias, float* __restrict__ mean,
                        float* __restrict__ var, float* __restrict__ rstd,
                        float* __restrict__ coef{rs_params}) {{
                    typedef cub::BlockReduce<JtBnWelford, {st_threads}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    int c = blockIdx.x;
                    JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                    float cs1 = 0.0f, cs2 = 0.0f, cx0 = 0.0f;
                    int ccnt = 0;
                    {_l2_loop(st_threads, 4, '''
                        float4 v = x[index];
                        if (ccnt == 0) cx0 = v.x;
                        float d0 = v.x - cx0, d1 = v.y - cx0, d2 = v.z - cx0, d3 = v.w - cx0;
                        cs1 += (d0 + d1) + (d2 + d3);
                        cs2 += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
                        ccnt += 4;
                        if (ccnt == 32) {
                            float dm = cs1 * 0.03125f;
                            JtBnWelford chunk{32.0f, cx0 + dm, fmaxf(0.0f, cs2 - cs1 * dm)};
                            local = JtBnWelfordSum()(local, chunk);
                            cs1 = 0.0f; cs2 = 0.0f; ccnt = 0;
                        }
                    ''')}
                    if (ccnt > 0) {{
                        float nf = (float)ccnt;
                        float dm = cs1 / nf;
                        JtBnWelford chunk{{nf, cx0 + dm, fmaxf(0.0f, cs2 - cs1 * dm)}};
                        local = JtBnWelfordSum()(local, chunk);
                    }}
                    JtBnWelford tot = BlockReduce(storage).Reduce(local, JtBnWelfordSum());
                    if (threadIdx.x == 0) {{
                        float variance = tot.m2 / tot.n;
                        float r = rsqrtf(variance + {eps:.9g}f);
                        float k = r * static_cast<float>(weight[c]);
                        mean[c] = tot.mean;
                        var[c] = variance;
                        rstd[c] = r;
                        coef[c] = k;
                        coef[{channels} + c] = static_cast<float>(bias[c]);
                        coef[{2 * channels} + c] = tot.mean;{rs_body}
                    }}
                }}
                """
            st_launch = (
                f"if (((size_t)in0_p & 15) == 0) "
                f"batch_norm_statistics_single_v4<<<{channels}, {st_threads}>>>("
                f"(const float4*)in0_p, in1_p, in2_p, out0_p, out1_p, out2_p, out3_p{rs_args});\n"
                f"else {st_launch}")
        stats_shapes += (coef_shape,)
        stats_dtypes += ("float32",)
        coef_index = 3
        stats_src = f"""
                __global__ static void __launch_bounds__({st_threads}) batch_norm_statistics_single(
                        const in0_type* __restrict__ x, const in1_type* __restrict__ weight,
                        const in2_type* __restrict__ bias, float* __restrict__ mean,
                        float* __restrict__ var, float* __restrict__ rstd,
                        float* __restrict__ coef{rs_params}) {{
                    typedef cub::BlockReduce<JtBnWelford, {st_threads}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    int c = blockIdx.x;
                    JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                    {_l2_loop(st_threads, 1, '''
                        float value = static_cast<float>(x[index]);
                        local.n += 1.0f;
                        float delta = value - local.mean;
                        local.mean += delta * __frcp_rn(local.n);
                        local.m2 += delta * (value - local.mean);
                    ''')}
                    JtBnWelford tot = BlockReduce(storage).Reduce(local, JtBnWelfordSum());
                    if (threadIdx.x == 0) {{
                        float variance = tot.m2 / tot.n;
                        float r = rsqrtf(variance + {eps:.9g}f);
                        float k = r * static_cast<float>(weight[c]);
                        mean[c] = tot.mean;
                        var[c] = variance;
                        rstd[c] = r;
                        coef[c] = k;
                        coef[{channels} + c] = static_cast<float>(bias[c]);
                        coef[{2 * channels} + c] = tot.mean;{rs_body}
                    }}
                }}
                {st_v4}
                {st_launch}
                CHECK(0 == cudaGetLastError());
                """
    else:
        rs_params, rs_args, rs_body = _running_stats_code(count, stats_mode, "total.mean", 5)
        stats_shapes += ((3 * parts,), coef_shape)
        stats_dtypes += ("float32", "float32")
        coef_index = 4
        stats_src = f"""
            __global__ static void batch_norm_statistics(
                    const in0_type* x, float* partial) {{
                typedef cub::BlockReduce<JtBnWelford, {_THREADS}> BlockReduce;
                __shared__ typename BlockReduce::TempStorage storage;
                // Welford per element. Shifted sums and squares lost a
                // factor of twenty against the two-pass variance over the
                // 800 K elements of an early ResNet-50 channel.
                JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                {_channel_loop(channels, spatial, count, per_segment, '''
                    float value = static_cast<float>(x[index]);
                    local.n += 1.0f;
                    float delta = value - local.mean;
                    local.mean += delta * __frcp_rn(local.n);
                    local.m2 += delta * (value - local.mean);
                ''')}
                JtBnWelford total = BlockReduce(storage).Reduce(local, JtBnWelfordSum());
                if (threadIdx.x == 0) {{
                    int slot = blockIdx.y * {channels} + channel;
                    partial[slot] = total.n;
                    partial[{parts} + slot] = total.mean;
                    partial[{2 * parts} + slot] = total.m2;
                }}
            }}
            {statistics_v4}
            __global__ static void batch_norm_finish(
                    const float* partial, const in1_type* weight,
                    const in2_type* bias, float* mean, float* var,
                    float* rstd, float* coef{rs_params}) {{
                int c = blockIdx.x * blockDim.x + threadIdx.x;
                if (c >= {channels}) return;
                JtBnWelford total{{0.0f, 0.0f, 0.0f}};
                for (int s = 0; s < {segments}; s++) {{
                    int slot = s * {channels} + c;
                    JtBnWelford part{{partial[slot], partial[{parts} + slot],
                                      partial[{2 * parts} + slot]}};
                    total = JtBnWelfordSum()(total, part);
                }}
                float variance = total.m2 / total.n;
                float r = rsqrtf(variance + {eps:.9g}f);
                float k = r * static_cast<float>(weight[c]);
                mean[c] = total.mean;
                var[c] = variance;
                rstd[c] = r;
                coef[c] = k;
                coef[{channels} + c] = static_cast<float>(bias[c]);
                coef[{2 * channels} + c] = total.mean;{rs_body}
            }}
            {statistics_launch}
            batch_norm_finish<<<{_per_channel(channels)}>>>(
                out3_p, in1_p, in2_p, out0_p, out1_p, out2_p, out4_p{rs_args});
            CHECK(0 == cudaGetLastError());
            """
    if stats_mode is not None:
        _, nbt_shape, nbt_dtype = stats_mode
        stats_shapes += ((channels,), (channels,))
        stats_dtypes += ("float32", "float32")
        if nbt_dtype is not None:
            stats_shapes += (nbt_shape,)
            stats_dtypes += (nbt_dtype,)

    if residual:
        apply_src = f"""
                {_elementwise("batch_norm_apply_residual",
                              "const in0_type* __restrict__ x, const in1_type* __restrict__ coef, "
                              "const in2_type* __restrict__ r, out0_type* __restrict__ y",
                              residual_body, residual_v4, total, spatial, channels, vector)}
                {_launch("batch_norm_apply_residual", "in0_p, in1_p, in2_p, out0_p",
                         ("in0_p", "in2_p", "out0_p"), total, vector)}
                CHECK(0 == cudaGetLastError());
                """
    else:
        apply_src = f"""
            {_elementwise("batch_norm_apply",
                          "const in0_type* __restrict__ x, const in1_type* __restrict__ coef, "
                          "out0_type* __restrict__ y",
                          apply_body, apply_v4, total, spatial, channels, vector)}
            {_launch("batch_norm_apply", "in0_p, in1_p, out0_p",
                     ("in0_p", "out0_p"), total, vector)}
            CHECK(0 == cudaGetLastError());
            """

    if use_l2_single:
        # Single-kernel L2-resident backward: each block processes one
        # channel's reduction immediately followed by its grad_x write
        # while that channel's x and grad_y remain hot in L2 cache.
        # Cap concurrent blocks so active channels fit inside ~52 MiB.
        bytes_per_ch = max(count * 8, 1)
        max_ch = max(16, (60 * 1024 * 1024) // bytes_per_ch)
        grid_bwd = min(channels, max_ch)
        bwd_threads = 512 if (count // vector) >= 8192 else 256
        bwd_l2_v4 = ""
        bwd_l2_launch = (
            f"batch_norm_backward_l2<<<{grid_bwd}, {bwd_threads}>>>("
            "in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, out1_p, out2_p);")
        if vector == 4:
            bwd_l2_v4 = f"""
                    __global__ static void __launch_bounds__({bwd_threads}) batch_norm_backward_l2_v4(
                            const float4* __restrict__ grad_y, const float4* __restrict__ x,
                            const in2_type* __restrict__ mean, const in3_type* __restrict__ rstd,
                            const in4_type* __restrict__ weight, const in5_type* __restrict__ fcoef,
                            float4* __restrict__ grad_x, out1_type* __restrict__ grad_weight,
                            out2_type* __restrict__ grad_bias) {{
                        typedef cub::BlockReduce<JtBnPair, {bwd_threads}> BlockReduce;
                        __shared__ typename BlockReduce::TempStorage storage;
                        __shared__ float s_k1, s_k2, s_k3;
                        for (int c = blockIdx.x; c < {channels}; c += gridDim.x) {{
                            float center = static_cast<float>(mean[c]);
                            float fk = fcoef[c], fb = fcoef[{channels} + c];
                            JtBnPair local{{0.0f, 0.0f}};
                            {_l2_loop(bwd_threads, 4, '''
                                float4 v = x[index], g = grad_y[index];
                                float d0 = jt_bn_act_grad(g.x, (v.x - center) * fk + fb);
                                float d1 = jt_bn_act_grad(g.y, (v.y - center) * fk + fb);
                                float d2 = jt_bn_act_grad(g.z, (v.z - center) * fk + fb);
                                float d3 = jt_bn_act_grad(g.w, (v.w - center) * fk + fb);
                                local.a += (d0 + d1) + (d2 + d3);
                                local.b += (d0 * (v.x - center) + d1 * (v.y - center))
                                    + (d2 * (v.z - center) + d3 * (v.w - center));
                            ''')}
                            JtBnPair tot = BlockReduce(storage).Reduce(local, JtBnPairSum());
                            if (threadIdx.x == 0) {{
                                float r = static_cast<float>(rstd[c]);
                                float sum_dy = tot.a;
                                float sum_dy_xhat = tot.b * r;
                                grad_bias[c] = out2_type(sum_dy);
                                grad_weight[c] = out1_type(sum_dy_xhat);
                                float k1 = r * static_cast<float>(weight[c]);
                                float k2 = -k1 * r * sum_dy_xhat / {count}.0f;
                                float k3 = -k1 * sum_dy / {count}.0f - k2 * center;
                                s_k1 = k1; s_k2 = k2; s_k3 = k3;
                            }}
                            __syncthreads();
                            float k1 = s_k1, k2 = s_k2, k3 = s_k3;
                            {_l2_loop(bwd_threads, 4, '''
                                float4 v = x[index], g = grad_y[index];
                                float d0 = jt_bn_act_grad(g.x, (v.x - center) * fk + fb);
                                float d1 = jt_bn_act_grad(g.y, (v.y - center) * fk + fb);
                                float d2 = jt_bn_act_grad(g.z, (v.z - center) * fk + fb);
                                float d3 = jt_bn_act_grad(g.w, (v.w - center) * fk + fb);
                                grad_x[index] = make_float4(
                                    k1 * d0 + k2 * v.x + k3, k1 * d1 + k2 * v.y + k3,
                                    k1 * d2 + k2 * v.z + k3, k1 * d3 + k2 * v.w + k3);
                            ''')}
                            __syncthreads();
                        }}
                    }}
                    """
            bwd_l2_launch = (
                f"if ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p) & 15) == 0) "
                f"batch_norm_backward_l2_v4<<<{grid_bwd}, {bwd_threads}>>>("
                f"(const float4*)in0_p, (const float4*)in1_p, in2_p, in3_p, in4_p, in5_p, "
                f"(float4*)out0_p, out1_p, out2_p);\n"
                f"else {bwd_l2_launch}")
        grad_src = f"""
                    __global__ static void __launch_bounds__({bwd_threads}) batch_norm_backward_l2(
                            const in0_type* __restrict__ grad_y, const in1_type* __restrict__ x,
                            const in2_type* __restrict__ mean, const in3_type* __restrict__ rstd,
                            const in4_type* __restrict__ weight, const in5_type* __restrict__ fcoef,
                            out0_type* __restrict__ grad_x, out1_type* __restrict__ grad_weight,
                            out2_type* __restrict__ grad_bias) {{
                        typedef cub::BlockReduce<JtBnPair, {bwd_threads}> BlockReduce;
                        __shared__ typename BlockReduce::TempStorage storage;
                        __shared__ float s_k1, s_k2, s_k3;
                        for (int c = blockIdx.x; c < {channels}; c += gridDim.x) {{
                            float center = static_cast<float>(mean[c]);
                            float fk = fcoef[c], fb = fcoef[{channels} + c];
                            JtBnPair local{{0.0f, 0.0f}};
                            {_l2_loop(bwd_threads, 1, '''
                                float v = static_cast<float>(x[index]);
                                float dy = jt_bn_act_grad(static_cast<float>(grad_y[index]),
                                                          (v - center) * fk + fb);
                                local.a += dy;
                                local.b += dy * (v - center);
                            ''')}
                            JtBnPair tot = BlockReduce(storage).Reduce(local, JtBnPairSum());
                            if (threadIdx.x == 0) {{
                                float r = static_cast<float>(rstd[c]);
                                float sum_dy = tot.a;
                                float sum_dy_xhat = tot.b * r;
                                grad_bias[c] = out2_type(sum_dy);
                                grad_weight[c] = out1_type(sum_dy_xhat);
                                float k1 = r * static_cast<float>(weight[c]);
                                float k2 = -k1 * r * sum_dy_xhat / {count}.0f;
                                float k3 = -k1 * sum_dy / {count}.0f - k2 * center;
                                s_k1 = k1; s_k2 = k2; s_k3 = k3;
                            }}
                            __syncthreads();
                            float k1 = s_k1, k2 = s_k2, k3 = s_k3;
                            {_l2_loop(bwd_threads, 1, '''
                                float v = static_cast<float>(x[index]);
                                float dy = jt_bn_act_grad(static_cast<float>(grad_y[index]),
                                                          (v - center) * fk + fb);
                                grad_x[index] = out0_type(k1 * dy + k2 * v + k3);
                            ''')}
                            __syncthreads();
                        }}
                    }}
                    {bwd_l2_v4}
                    {bwd_l2_launch}
                    CHECK(0 == cudaGetLastError());
                    """
    else:
        scratch_shapes = ((2 * parts,), coef_shape)
        grad_src = f"""
                __global__ static void batch_norm_backward_sums(
                        const in0_type* grad_y, const in1_type* x,
                        const in2_type* mean, const in5_type* fcoef, float* partial) {{
                    typedef cub::BlockReduce<JtBnPair, {_THREADS}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    float center = static_cast<float>(mean[blockIdx.x]);
                    float fk = fcoef[blockIdx.x], fb = fcoef[{channels} + blockIdx.x];
                    JtBnPair local{{0.0f, 0.0f}};
                    {_channel_loop(channels, spatial, count, per_segment, '''
                        float v = static_cast<float>(x[index]);
                        float dy = jt_bn_act_grad(static_cast<float>(grad_y[index]),
                                                  (v - center) * fk + fb);
                        local.a += dy;
                        local.b += dy * (v - center);
                    ''')}
                    JtBnPair total = BlockReduce(storage).Reduce(local, JtBnPairSum());
                    if (threadIdx.x == 0) {{
                        int slot = blockIdx.y * {channels} + channel;
                        partial[slot] = total.a;
                        partial[{parts} + slot] = total.b;
                    }}
                }}
                {sums_v4}
                __global__ static void batch_norm_backward_finish(
                        const float* partial, const in2_type* mean,
                        const in3_type* rstd, const in4_type* weight,
                        out1_type* grad_weight, out2_type* grad_bias,
                        float* coef) {{
                    int c = blockIdx.x * blockDim.x + threadIdx.x;
                    if (c >= {channels}) return;
                    float sum_dy = 0.0f, sum_dy_centered = 0.0f;
                    for (int s = 0; s < {segments}; s++) {{
                        sum_dy += partial[s * {channels} + c];
                        sum_dy_centered += partial[{parts} + s * {channels} + c];
                    }}
                    float r = static_cast<float>(rstd[c]);
                    float sum_dy_xhat = sum_dy_centered * r;
                    grad_bias[c] = out2_type(sum_dy);
                    grad_weight[c] = out1_type(sum_dy_xhat);
                    // grad_x = r * w * (dy - mean(dy) - xhat * mean(dy * xhat)),
                    // written as k1 * dy + k2 * x + k3.
                    float k1 = r * static_cast<float>(weight[c]);
                    float k2 = -k1 * r * sum_dy_xhat / {count}.0f;
                    float k3 = -k1 * sum_dy / {count}.0f
                        - k2 * static_cast<float>(mean[c]);
                    coef[c] = k1;
                    coef[{channels} + c] = k2;
                    coef[{2 * channels} + c] = k3;
                }}
                {_elementwise("batch_norm_backward_apply",
                              "const in0_type* grad_y, const in1_type* x, "
                              "const float* fcoef, const float* coef, out0_type* grad_x",
                              grad_body, grad_v4, total, spatial, channels, vector)}
                {sums_launch}
                batch_norm_backward_finish<<<{_per_channel(channels)}>>>(
                    out3_p, in2_p, in3_p, in4_p, out1_p, out2_p, out4_p);
                {_launch("batch_norm_backward_apply", "in0_p, in1_p, in5_p, out4_p, out0_p",
                         ("in0_p", "in1_p", "out0_p"), total, vector)}
                CHECK(0 == cudaGetLastError());
                """

    def statistics(x, weight, bias, running_inputs=()):
        outputs = jt.code(
            stats_shapes, stats_dtypes, [x, weight, bias, *running_inputs],
            cuda_header=header, cuda_src=stats_src,
        )
        # Segmented reductions also produce a scratch buffer before coef.
        base = (outputs[0], outputs[1], outputs[2], outputs[coef_index])
        if stats_mode is None:
            return base, None
        extra = outputs[coef_index + 1:]
        return base, extra

    def apply(x, coef, r):
        inputs = [x, coef, r] if residual else [x, coef]
        return jt.code(x.shape, x.dtype, inputs, cuda_header=header, cuda_src=apply_src)

    class BatchNormCUDA(jt.Function):
        _SKIP_REBIND_KEYS = _BN_SKIP_REBIND_KEYS
        # The statistics and the output are separate operators so that an
        # activation taken into the pass (`_batch_norm_cuda_statistics`) can
        # reuse a call's statistics -- which the running buffers read -- and
        # replace only its output.
        def execute(self, x, weight, bias, *rest):
            r, stats = (rest[0], rest[1:]) if residual else (None, rest)
            if stats:
                mean, var, rstd, coef = stats
            else:
                running_inputs = getattr(self, "_running_inputs", ())
                (mean, var, rstd, coef), updated = statistics(x, weight, bias, running_inputs)
                self.updated_running = updated
            y = apply(x, coef, r)
            self.output = y if residual else None
            self.stats_given = len(stats)
            self.saved = (x, mean, rstd, weight, coef, bias) if (act and not residual) else (x, mean, rstd, weight, coef)
            self._eps = float(eps)
            # The statistics the step computed anyway, for the running
            # buffers; outside the tape, like the buffers themselves.
            if not stats:
                self.all_statistics = (mean.stop_grad(), var.stop_grad(),
                                       rstd.stop_grad(), coef.stop_grad())
            return y

        def grad(self, grad_y):
            if act and not residual:
                x, mean, rstd, weight, fcoef, bias = self.saved
            else:
                x, mean, rstd, weight, fcoef = self.saved
                bias = None
            if residual:
                # relu's gradient, from the output; the residual's is the same.
                grad_y = grad_y * (self.output > 0.0).cast(grad_y.dtype)
            if requested_by_torch_autograd():
                # The fused first-order kernel remains below. Recompute the
                # training statistics with differentiable reductions only when
                # a retained graph is requested for a Hessian/HVP.
                dims = (0,) + tuple(range(2, x.ndim))
                mean_graph = jt.mean(x, dims=dims, keepdims=True)
                deviation = x - mean_graph
                var_graph = jt.mean(deviation * deviation, dims=dims, keepdims=True)
                rstd_graph = jt.rsqrt(var_graph + self._eps)
                xhat = deviation * rstd_graph
                if isinstance(weight, jt.Var):
                    w_view = weight.reshape((1, int(weight.shape[0])) + (1,) * (x.ndim - 2))
                else:
                    w_view = weight
                if act and not residual:
                    b_view = (
                        bias.reshape((1, int(bias.shape[0])) + (1,) * (x.ndim - 2))
                        if isinstance(bias, jt.Var) else bias
                    )
                    z_graph = xhat * w_view + b_view
                    if act == "relu":
                        grad_y = grad_y * (z_graph > 0.0).cast(grad_y.dtype)
                    elif act == "hardswish":
                        mid = grad_y * ((2.0 * z_graph + 3.0) * (1.0 / 6.0))
                        grad_y = jt.ternary(
                            z_graph <= -3.0, 0.0, jt.ternary(z_graph >= 3.0, grad_y, mid)
                        )
                weighted = grad_y * w_view
                mean_g = jt.mean(weighted, dims=dims, keepdims=True)
                mean_gx = jt.mean(weighted * xhat, dims=dims, keepdims=True)
                grad_x = rstd_graph * (weighted - mean_g - xhat * mean_gx)
                grad_weight = (grad_y * xhat).sum(dims).reshape(weight.shape) if isinstance(weight, jt.Var) else None
                grad_bias = grad_y.sum(dims).reshape(weight.shape) if isinstance(weight, jt.Var) else None
                grad_residual = (grad_y,) if residual else ()
                return (grad_x, grad_weight, grad_bias) + grad_residual + (None,) * self.stats_given
            w_shape, w_dtype = weight.shape, weight.dtype
            shapes = (grad_y.shape, w_shape, w_shape)
            dtypes = (grad_y.dtype, w_dtype, w_dtype)
            if not use_l2_single:
                shapes += scratch_shapes
                dtypes += ("float32", "float32")
            outputs = jt.code(
                shapes, dtypes, [grad_y, x, mean, rstd, weight, fcoef],
                cuda_header=header, cuda_src=grad_src,
            )
            grad_residual = (grad_y,) if residual else ()
            return (outputs[0], outputs[1], outputs[2]) + grad_residual + (None,) * self.stats_given

    return BatchNormCUDA


def _nhwc_blocks(channels, count):
    """Launch shape of an NHWC reduction: lanes over float4s of channels,
    rows over the rest of the block and over (row) segments."""
    lanes = channels // 4
    tx = min(lanes, 32)
    ty = _THREADS // tx
    tiles = -(-lanes // tx)
    segments = max(1, min(-(-_TARGET_BLOCKS // tiles), count // (ty * _MIN_PER_THREAD)))
    per_segment = -(-count // segments)
    return tx, ty, tiles, segments, per_segment


def _nhwc_reduction(name, args, fields, setup, body, store, tx, ty, tiles, per_segment, count):
    """A kernel folding rows of NHWC float4s into `fields` per lane, then over
    the block's rows (shared memory tree), then storing through `store`."""
    width = 1
    while width < ty:
        width *= 2
    declare = "\n".join(f"float {f}[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};" for f in fields)
    save = "\n".join(f"for (int k = 0; k < 4; k++) shared[{i * 4} + k][ty][tx] = {f}[k];"
                      for i, f in enumerate(fields))
    load = "\n".join(f"for (int k = 0; k < 4; k++) {f}[k] = shared[{i * 4} + k][ty][tx];"
                      for i, f in enumerate(fields))
    return f"""
    __global__ static void {name}({args}) {{
        __shared__ float shared[{4 * len(fields)}][{ty}][{tx}];
        int tx = threadIdx.x % {tx}, ty = threadIdx.x / {tx};
        int lane = blockIdx.x * {tx} + tx;
        long long begin = (long long)blockIdx.y * {per_segment};
        long long end = begin + {per_segment};
        if (end > {count}) end = {count};
        {declare}
        if (lane < {tiles * tx} && lane * 4 < CHANNELS) {{
            {setup}
            for (long long r = begin + ty; r < end; r += {ty}) {{
                long long item = r * (CHANNELS / 4) + lane;
                {body}
            }}
        }}
        {save}
        __syncthreads();
        for (int span = {width // 2}; span > 0; span >>= 1) {{
            if (ty < span && ty + span < {ty}) {{
                {load.replace("[ty][tx]", "[ty + span][tx]").replace("] = shared", "] = shared").replace("float ", "")}
            }}
            __syncthreads();
        }}
        if (ty == 0 && lane * 4 < CHANNELS) {{
            {load}
            {store}
        }}
    }}
    """


@lru_cache(maxsize=128)
def _batch_norm_nhwc_cls(count, channels, eps, act="", residual=False, stats_mode=None):
    """The training batch norm over dense NHWC storage: `x` is [N, H, W, C]
    with `count` = N * H * W rows, the channels innermost.

    What a channels-last convolution hands out in training
    (`jittor.nn.backends.cudnn.channels_last_training`). The arithmetic,
    the statistics' partial layout and the finish kernels are those of
    `_batch_norm_cuda_cls`; only the walks differ: a reduction's lanes cover
    four channels each and its threads step over rows, so a warp reads 512
    contiguous bytes of one row, and an elementwise pass finds a float4's
    channels as `item % (C / 4)`.
    """
    assert channels % 4 == 0, channels
    total = count * channels
    tx, ty, tiles, segments, per_segment = _nhwc_blocks(channels, count)
    parts = segments * channels
    forward_act, grad_act = _ACTIVATIONS[act]
    if residual:
        assert act == "relu", act
        grad_act = _ACTIVATIONS[""][1]
    # Center before scaling. Expanding the affine around zero can lose
    # the learned bias or change the sign at a ReLU threshold.
    header = _header(_WELFORD, _PAIR) + f"""
    #define CHANNELS {channels}
    __device__ __forceinline__ float jt_bn_act(float z) {{ {forward_act} }}
    __device__ __forceinline__ float jt_bn_act_grad(float gs, float z) {{ {grad_act} }}
    __device__ __forceinline__ float4 jt_bn_ld4(const float* p, int lane) {{
        return reinterpret_cast<const float4*>(p)[lane];
    }}
    """
    grid = f"dim3({tiles}, {segments}), {_THREADS if tx * ty == _THREADS else tx * ty}"
    elementwise_blocks = max(1, min(-(-(total // 4) // _THREADS), 65535 * 8))

    def elementwise(name, args, body):
        return f"""
        __global__ static void {name}({args}) {{
            long long stride = (long long)gridDim.x * blockDim.x;
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
                    i < {total // 4}LL; i += stride) {{
                int lane = (int)(i % (CHANNELS / 4));
                {body}
            }}
        }}
        """

    statistics_kernel = _nhwc_reduction(
        "batch_norm_statistics_nhwc", "const float* x_, float* partial",
        ("n", "mean", "m2"), "const float4* x = (const float4*)x_;", """
            float4 v4 = x[item];
            float v[4] = {v4.x, v4.y, v4.z, v4.w};
            float count = n[0] + 1.0f, inv = __frcp_rn(count);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float delta = v[k] - mean[k];
                mean[k] += delta * inv;
                m2[k] += delta * (v[k] - mean[k]);
                n[k] = count;
            }
        """, f"""
            for (int k = 0; k < 4; k++) {{
                int slot = blockIdx.y * CHANNELS + lane * 4 + k;
                partial[slot] = n[k];
                partial[{parts} + slot] = mean[k];
                partial[{2 * parts} + slot] = m2[k];
            }}
        """, tx, ty, tiles, per_segment, count)
    # The tree step folds Welford states, not sums: patch its combine.
    assert "n[k] = shared[0 + k][ty + span][tx]" in statistics_kernel
    statistics_kernel = statistics_kernel.replace(
        """for (int k = 0; k < 4; k++) n[k] = shared[0 + k][ty + span][tx];
for (int k = 0; k < 4; k++) mean[k] = shared[4 + k][ty + span][tx];
for (int k = 0; k < 4; k++) m2[k] = shared[8 + k][ty + span][tx];""",
        """for (int k = 0; k < 4; k++) {
                    JtBnWelford a{shared[0 + k][ty][tx], shared[4 + k][ty][tx], shared[8 + k][ty][tx]};
                    JtBnWelford b{shared[0 + k][ty + span][tx], shared[4 + k][ty + span][tx], shared[8 + k][ty + span][tx]};
                    JtBnWelford c = JtBnWelfordSum()(a, b);
                    shared[0 + k][ty][tx] = c.n; shared[4 + k][ty][tx] = c.mean; shared[8 + k][ty][tx] = c.m2;
                }""")
    sums_kernel = _nhwc_reduction(
        "batch_norm_backward_sums_nhwc",
        "const float* grad_y_, const float* x_, const float* mean_, const float* fcoef, float* partial",
        ("a", "b"), """
            const float4* grad_y = (const float4*)grad_y_;
            const float4* x = (const float4*)x_;
            float4 m4 = jt_bn_ld4(mean_, lane), k4 = jt_bn_ld4(fcoef, lane);
            float4 b4 = jt_bn_ld4(fcoef + CHANNELS, lane);
            float center[4] = {m4.x, m4.y, m4.z, m4.w};
            float fk[4] = {k4.x, k4.y, k4.z, k4.w}, fb[4] = {b4.x, b4.y, b4.z, b4.w};
        """, """
            float4 g4 = grad_y[item], v4 = x[item];
            float g[4] = {g4.x, g4.y, g4.z, g4.w}, v[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float d = jt_bn_act_grad(g[k], (v[k] - center[k]) * fk[k] + fb[k]);
                a[k] += d;
                b[k] += d * (v[k] - center[k]);
            }
        """, f"""
            for (int k = 0; k < 4; k++) {{
                int slot = blockIdx.y * CHANNELS + lane * 4 + k;
                partial[slot] = a[k];
                partial[{parts} + slot] = b[k];
            }}
        """, tx, ty, tiles, per_segment, count)
    assert "a[k] = shared[0 + k][ty + span][tx]" in sums_kernel
    sums_kernel = sums_kernel.replace(
        """for (int k = 0; k < 4; k++) a[k] = shared[0 + k][ty + span][tx];
for (int k = 0; k < 4; k++) b[k] = shared[4 + k][ty + span][tx];""",
        """for (int k = 0; k < 4; k++) {
                    shared[0 + k][ty][tx] += shared[0 + k][ty + span][tx];
                    shared[4 + k][ty][tx] += shared[4 + k][ty + span][tx];
                }""")

    assert "n[k] = shared[0 + k][ty + span][tx]" not in statistics_kernel
    assert "a[k] = shared[0 + k][ty + span][tx]" not in sums_kernel
    apply_kernel = elementwise(
        "batch_norm_apply_nhwc", "const float* x, const float* coef, float* y", """
            float4 v = reinterpret_cast<const float4*>(x)[i];
            float4 k = jt_bn_ld4(coef, lane), b = jt_bn_ld4(coef + CHANNELS, lane);
            float4 m = jt_bn_ld4(coef + 2 * CHANNELS, lane);
            reinterpret_cast<float4*>(y)[i] = make_float4(
                jt_bn_act((v.x - m.x) * k.x + b.x), jt_bn_act((v.y - m.y) * k.y + b.y),
                jt_bn_act((v.z - m.z) * k.z + b.z), jt_bn_act((v.w - m.w) * k.w + b.w));
        """)
    residual_kernel = elementwise(
        "batch_norm_apply_residual_nhwc",
        "const float* x, const float* coef, const float* r, float* y", """
            float4 v = reinterpret_cast<const float4*>(x)[i];
            float4 s = reinterpret_cast<const float4*>(r)[i];
            float4 k = jt_bn_ld4(coef, lane), b = jt_bn_ld4(coef + CHANNELS, lane);
            float4 m = jt_bn_ld4(coef + 2 * CHANNELS, lane);
            reinterpret_cast<float4*>(y)[i] = make_float4(
                jt_bn_act((v.x - m.x) * k.x + b.x + s.x), jt_bn_act((v.y - m.y) * k.y + b.y + s.y),
                jt_bn_act((v.z - m.z) * k.z + b.z + s.z), jt_bn_act((v.w - m.w) * k.w + b.w + s.w));
        """)
    backward_apply_kernel = elementwise(
        "batch_norm_backward_apply_nhwc",
        "const float* grad_y, const float* x, const float* fcoef, const float* coef, float* grad_x", """
            float4 gs = reinterpret_cast<const float4*>(grad_y)[i];
            float4 v = reinterpret_cast<const float4*>(x)[i];
            float4 fk = jt_bn_ld4(fcoef, lane), fb = jt_bn_ld4(fcoef + CHANNELS, lane);
            float4 m = jt_bn_ld4(fcoef + 2 * CHANNELS, lane);
            float4 k1 = jt_bn_ld4(coef, lane), k2 = jt_bn_ld4(coef + CHANNELS, lane);
            float4 k3 = jt_bn_ld4(coef + 2 * CHANNELS, lane);
            float g0 = jt_bn_act_grad(gs.x, (v.x - m.x) * fk.x + fb.x);
            float g1 = jt_bn_act_grad(gs.y, (v.y - m.y) * fk.y + fb.y);
            float g2 = jt_bn_act_grad(gs.z, (v.z - m.z) * fk.z + fb.z);
            float g3 = jt_bn_act_grad(gs.w, (v.w - m.w) * fk.w + fb.w);
            reinterpret_cast<float4*>(grad_x)[i] = make_float4(
                k1.x * g0 + k2.x * v.x + k3.x, k1.y * g1 + k2.y * v.y + k3.y,
                k1.z * g2 + k2.z * v.z + k3.z, k1.w * g3 + k2.w * v.w + k3.w);
        """)
    launch = f"<<<{elementwise_blocks}, {_THREADS}>>>"

    coef_shape = (3 * channels,)
    stats_shapes = ((channels,),) * 3 + ((3 * parts,), coef_shape)
    stats_dtypes = ("float32",) * 5
    rs_params, rs_args, rs_body = _running_stats_code(count, stats_mode, "total.mean", 5)
    if stats_mode is not None:
        _, nbt_shape, nbt_dtype = stats_mode
        stats_shapes += ((channels,), (channels,))
        stats_dtypes += ("float32", "float32")
        if nbt_dtype is not None:
            stats_shapes += (nbt_shape,)
            stats_dtypes += (nbt_dtype,)
    partial_shape = (2 * parts,)
    stats_src = f"""
            {statistics_kernel}
            __global__ static void batch_norm_finish(
                    const float* partial, const in1_type* weight,
                    const in2_type* bias, float* mean, float* var,
                    float* rstd, float* coef{rs_params}) {{
                // A warp per channel: a narrow layer has a thousand segments.
                int c = blockIdx.x;
                JtBnWelford total{{0.0f, 0.0f, 0.0f}};
                for (int s = threadIdx.x; s < {segments}; s += 32) {{
                    int slot = s * {channels} + c;
                    JtBnWelford part{{partial[slot], partial[{parts} + slot],
                                      partial[{2 * parts} + slot]}};
                    total = JtBnWelfordSum()(total, part);
                }}
                for (int offset = 16; offset > 0; offset >>= 1) {{
                    JtBnWelford other{{__shfl_down_sync(0xffffffffu, total.n, offset),
                                       __shfl_down_sync(0xffffffffu, total.mean, offset),
                                       __shfl_down_sync(0xffffffffu, total.m2, offset)}};
                    total = JtBnWelfordSum()(total, other);
                }}
                if (threadIdx.x) return;
                float variance = total.m2 / total.n;
                float r = rsqrtf(variance + {eps:.9g}f);
                float k = r * static_cast<float>(weight[c]);
                mean[c] = total.mean;
                var[c] = variance;
                rstd[c] = r;
                coef[c] = k;
                coef[{channels} + c] = static_cast<float>(bias[c]);
                coef[{2 * channels} + c] = total.mean;{rs_body}
            }}
            {{ auto jt_bn_error = cudaGetLastError(); CHECK(jt_bn_error == cudaSuccess) << "before batch norm statistics: " << cudaGetErrorString(jt_bn_error); }}
            batch_norm_statistics_nhwc<<<{grid}>>>(in0_p, out3_p);
            {{ auto jt_bn_error = cudaGetLastError(); CHECK(jt_bn_error == cudaSuccess) << "after batch norm statistics: " << cudaGetErrorString(jt_bn_error); }}
            batch_norm_finish<<<{channels}, 32>>>(
                out3_p, in1_p, in2_p, out0_p, out1_p, out2_p, out4_p{rs_args});
            {{ auto jt_bn_error = cudaGetLastError(); CHECK(jt_bn_error == cudaSuccess) << cudaGetErrorString(jt_bn_error); }}
            """

    if residual:
        apply_src = f"""
                {residual_kernel}
                batch_norm_apply_residual_nhwc{launch}(in0_p, in1_p, in2_p, out0_p);
                {{ auto jt_bn_error = cudaGetLastError(); CHECK(jt_bn_error == cudaSuccess) << cudaGetErrorString(jt_bn_error); }}
                """
    else:
        apply_src = f"""
            {apply_kernel}
            batch_norm_apply_nhwc{launch}(in0_p, in1_p, out0_p);
            {{ auto jt_bn_error = cudaGetLastError(); CHECK(jt_bn_error == cudaSuccess) << cudaGetErrorString(jt_bn_error); }}
            """

    grad_src = f"""
                {sums_kernel}
                __global__ static void batch_norm_backward_finish(
                        const float* partial, const in2_type* mean,
                        const in3_type* rstd, const in4_type* weight,
                        out1_type* grad_weight, out2_type* grad_bias,
                        float* coef) {{
                    int c = blockIdx.x;
                    float sum_dy = 0.0f, sum_dy_centered = 0.0f;
                    for (int s = threadIdx.x; s < {segments}; s += 32) {{
                        sum_dy += partial[s * {channels} + c];
                        sum_dy_centered += partial[{parts} + s * {channels} + c];
                    }}
                    for (int offset = 16; offset > 0; offset >>= 1) {{
                        sum_dy += __shfl_down_sync(0xffffffffu, sum_dy, offset);
                        sum_dy_centered += __shfl_down_sync(0xffffffffu, sum_dy_centered, offset);
                    }}
                    if (threadIdx.x) return;
                    float r = static_cast<float>(rstd[c]);
                    float sum_dy_xhat = sum_dy_centered * r;
                    grad_bias[c] = out2_type(sum_dy);
                    grad_weight[c] = out1_type(sum_dy_xhat);
                    float k1 = r * static_cast<float>(weight[c]);
                    float k2 = -k1 * r * sum_dy_xhat / {count}.0f;
                    float k3 = -k1 * sum_dy / {count}.0f
                        - k2 * static_cast<float>(mean[c]);
                    coef[c] = k1;
                    coef[{channels} + c] = k2;
                    coef[{2 * channels} + c] = k3;
                }}
                {backward_apply_kernel}
                batch_norm_backward_sums_nhwc<<<{grid}>>>(in0_p, in1_p, in2_p, in5_p, out3_p);
                batch_norm_backward_finish<<<{channels}, 32>>>(
                    out3_p, in2_p, in3_p, in4_p, out1_p, out2_p, out4_p);
                batch_norm_backward_apply_nhwc{launch}(in0_p, in1_p, in5_p, out4_p, out0_p);
                {{ auto jt_bn_error = cudaGetLastError(); CHECK(jt_bn_error == cudaSuccess) << cudaGetErrorString(jt_bn_error); }}
                """

    def statistics(x, weight, bias, running_inputs=()):
        outputs = jt.code(
            stats_shapes, stats_dtypes, [x, weight, bias, *running_inputs],
            cuda_header=header, cuda_src=stats_src,
        )
        # Segmented reductions also produce a scratch buffer before coef.
        base = (outputs[0], outputs[1], outputs[2], outputs[4])
        if stats_mode is None:
            return base, None
        return base, outputs[5:]

    def apply(x, coef, r):
        inputs = [x, coef, r] if residual else [x, coef]
        return jt.code(x.shape, x.dtype, inputs, cuda_header=header, cuda_src=apply_src)

    class BatchNormNHWC(jt.Function):
        _SKIP_REBIND_KEYS = _BN_SKIP_REBIND_KEYS
        # As `_batch_norm_cuda_cls`'s class, over [N, H, W, C] storage.
        def execute(self, x, weight, bias, *rest):
            r, stats = (rest[0], rest[1:]) if residual else (None, rest)
            if stats:
                mean, var, rstd, coef = stats
            else:
                running_inputs = getattr(self, "_running_inputs", ())
                (mean, var, rstd, coef), updated = statistics(x, weight, bias, running_inputs)
                self.updated_running = updated
            y = apply(x, coef, r)
            self.output = y if residual else None
            self.stats_given = len(stats)
            self.saved = x, mean, rstd, weight, coef
            if not stats:
                self.all_statistics = (mean.stop_grad(), var.stop_grad(),
                                       rstd.stop_grad(), coef.stop_grad())
            return y

        def grad(self, grad_y):
            x, mean, rstd, weight, fcoef = self.saved
            if residual:
                grad_y = grad_y * (self.output > 0.0).cast(grad_y.dtype)
            if not grad_y._storage_is_contiguous() or grad_y._storage_offset():
                grad_y = grad_y.clone()
            w_shape, w_dtype = weight.shape, weight.dtype
            shapes = (grad_y.shape, w_shape, w_shape, partial_shape, coef_shape)
            dtypes = (grad_y.dtype, w_dtype, w_dtype, "float32", "float32")
            outputs = jt.code(
                shapes, dtypes, [grad_y, x, mean, rstd, weight, fcoef],
                cuda_header=header, cuda_src=grad_src,
            )
            grad_residual = (grad_y,) if residual else ()
            return (outputs[0], outputs[1], outputs[2]) + grad_residual + (None,) * self.stats_given

    return BatchNormNHWC


def _nhwc_source(x):
    """The dense NHWC storage `x` reads, when the NHWC kernels can serve it."""
    if x.ndim != 4 or x.shape[1] % 4 or _dtype_name(x.dtype) != "float32":
        return None
    return channels_last_source(x)


def _spatial_size(shape):
    return reduce(operator.mul, shape[2:], 1)


def _supports_batch_norm_training(x, weight, bias, eps):
    if not isinstance(weight, jt.Var) or not isinstance(bias, jt.Var):
        return False
    shape = x.shape
    ndim = len(shape)
    if ndim < 3:
        return False
    if ndim == 4:
        n, c = shape[0], shape[1]
        spatial = shape[2] * shape[3]
    else:
        if not x._storage_is_contiguous() or x._storage_offset():
            return False
        n, c = shape[0], shape[1]
        spatial = _spatial_size(shape)
    if (n <= 0 or c <= 0 or spatial <= 0
            or weight.numel() != c or bias.numel() != c):
        return False
    eps = float(eps)
    return math.isfinite(eps) and eps > 0.0


def _apply_running_updates(running_inputs, updated):
    if not updated:
        return False
    running_inputs[0].update(updated[0].stop_grad())
    running_inputs[1].update(updated[1].stop_grad())
    if len(running_inputs) == 3:
        running_inputs[2].update(updated[2].stop_grad())
    return True


@optional_kernel("nn.batch_norm.training_statistics", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("float32",),
                 supports=_supports_batch_norm_training)
def _batch_norm_cuda_statistics(x, weight, bias, eps, running_stats=None,
                                return_updated=False):
    """``(y, mean, var)``: the output and the biased batch statistics it used.

    When ``running_stats=(running_mean, running_var, momentum, num_batches_tracked)``
    is provided and eligible, the running buffer updates are folded into the
    statistics finish kernel with zero extra kernel launches.
    """
    shape = x.shape
    ndim = len(shape)
    if (ndim == 4
            and (jt.flags.no_grad or (not weight.requires_grad and not bias.requires_grad))
            and not requested_by_torch_autograd()):
        from .batch_norm_frozen_cuda import _frozen_batch_norm_statistics
        frozen = _frozen_batch_norm_statistics(x, weight, bias, eps)
        if frozen is not None:
            return (*frozen, False) if return_updated else frozen
    n = int(shape[0])
    c = int(shape[1])
    dtype = _dtype_name(x.dtype)
    if ndim == 4 and c % 4 == 0 and dtype == "float32":
        source = channels_last_source(x)
        if source is None:
            # Accept a convolution's offered layout only if its view is usable.
            offered = take_channels_last(x)
            if offered is not None:
                source = _nhwc_source(offered)
        if source is not None and not requested_by_torch_autograd():
            res = _batch_norm_nhwc_statistics(
                source, tuple(shape), weight, bias, eps, running_stats=running_stats
            )
            return res if return_updated else res[:3]
    spatial = int(shape[2]) * int(shape[3]) if ndim == 4 else _spatial_size(shape)
    stats_mode, running_inputs = _running_stats_mode(
        x, c, n * spatial, running_stats, x_is_fp32=(dtype == "float32")
    )
    key = (n, c, spatial, float(eps), _vector(dtype, spatial))
    # As in Function.apply, a fresh instance already is a one-shot context.
    call = object.__new__(_batch_norm_cuda_cls(*key, stats_mode=stats_mode))
    if running_inputs:
        call._running_inputs = running_inputs
    y = call._run_call(x, weight, bias)
    updated_flag = _apply_running_updates(running_inputs, getattr(call, "updated_running", None))
    stats = call.all_statistics
    mean, var = stats[:2]

    def fuse_activation(act):
        # `relu(y)` asks for this while y is still unexecuted: the same
        # statistics, which the running buffers read and which therefore run
        # anyway, and an output with the activation applied in the same pass
        # -- and its gradient taken inside the backward's. y stays a graph node
        # nobody runs unless something else reads it.
        if act not in _ACTIVATIONS:
            return None
        fused = object.__new__(_batch_norm_cuda_cls(*key, act))
        return fused._run_call(x, weight, bias, *stats)

    def fuse_residual(act, r):
        # `relu(y + r)`, a bottleneck's output: the add in the same pass too.
        # A ResNet-50 training step spent 5.0 ms on the add and relu alone.
        if (act != "relu" or tuple(r.shape) != tuple(shape)
                or _dtype_name(r.dtype) != dtype):
            return None
        fused = object.__new__(_batch_norm_cuda_cls(*key, act, True))
        return fused._run_call(x, weight, bias, r, *stats)
    offer_activation(y, fuse_activation, residual=fuse_residual)
    return (y, mean, var, updated_flag) if return_updated else (y, mean, var)


def _batch_norm_nhwc_statistics(source, shape, weight, bias, eps, running_stats=None):
    """`_batch_norm_cuda_statistics` for an NCHW view of NHWC storage: the
    kernels read the storage as it lies, and the output goes out the same
    way, so a channels-last convolution chain stays channels-last."""
    count = shape[0] * shape[2] * shape[3]
    stats_mode, running_inputs = _running_stats_mode(
        source, shape[1], count, running_stats, x_is_fp32=True
    )
    key = (count, shape[1], float(eps))
    call = object.__new__(_batch_norm_nhwc_cls(*key, stats_mode=stats_mode))
    if running_inputs:
        call._running_inputs = running_inputs
    out = call._run_call(source, weight, bias)
    updated_flag = _apply_running_updates(running_inputs, getattr(call, "updated_running", None))
    y = channels_last_view(out)
    stats = call.all_statistics
    mean, var = stats[:2]
    storage_shape = (shape[0], shape[2], shape[3], shape[1])

    def fuse_activation(act):
        if act not in _ACTIVATIONS:
            return None
        fused = object.__new__(_batch_norm_nhwc_cls(*key, act))
        return channels_last_view(fused._run_call(source, weight, bias, *stats))

    def fuse_residual(act, r, storage=False):
        # `r` is an NCHW view of NHWC storage or, found through an add kept
        # channels-last, that storage itself.
        if act != "relu" or _dtype_name(r.dtype) != "float32":
            return None
        if storage:
            ok = tuple(r.shape) == storage_shape \
                and r._storage_is_contiguous() and not r._storage_offset()
            residual = r if ok else None
        else:
            residual = channels_last_source(r) if tuple(r.shape) == shape else None
        if residual is None:
            return None
        fused = object.__new__(_batch_norm_nhwc_cls(*key, act, True))
        return channels_last_view(
            fused._run_call(source, weight, bias, residual, *stats))
    offer_activation(y, fuse_activation, residual=fuse_residual, storage=out)
    return y, mean, var, updated_flag


@optional_kernel("nn.batch_norm.training", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("float32",),
                 supports=_supports_batch_norm_training)
def _batch_norm_cuda(x, weight, bias, eps):
    return _batch_norm_cuda_statistics(x, weight, bias, eps)[0]


@lru_cache(maxsize=128)
def _batch_norm_eval_cuda_cls(batch, channels, spatial, eps, vector):
    count = batch * spatial
    total = count * channels
    segments, per_segment = _segments(channels, count)
    header = _header(_PAIR)
    parts = segments * channels
    apply_v4 = """
        float4 v = reinterpret_cast<const float4*>(x)[i];
        float k = coef[c], b = coef[%d + c];
        reinterpret_cast<float4*>(y)[i] =
            make_float4(v.x * k + b, v.y * k + b, v.z * k + b, v.w * k + b);
    """ % channels
    apply_body = """
        y[i] = out0_type(static_cast<float>(x[i]) * coef[c] + coef[%d + c]);
    """ % channels
    grad_v4 = """
        float4 g = reinterpret_cast<const float4*>(grad_y)[i];
        float k = coef[c];
        reinterpret_cast<float4*>(grad_x)[i] =
            make_float4(g.x * k, g.y * k, g.z * k, g.w * k);
    """
    grad_body = """
        grad_x[i] = out0_type(static_cast<float>(grad_y[i]) * coef[c]);
    """
    # coef = [weight * rstd, bias - mean * weight * rstd, rstd]
    coefficients = f"""
    __global__ static void batch_norm_eval_coefficients(
            const in1_type* weight, const in2_type* bias, const in3_type* mean,
            const in4_type* variance, float* coef) {{
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= {channels}) return;
        float r = rsqrtf(static_cast<float>(variance[c]) + {eps:.9g}f);
        float k = r * static_cast<float>(weight[c]);
        coef[c] = k;
        coef[{channels} + c] = static_cast<float>(bias[c])
            - static_cast<float>(mean[c]) * k;
        coef[{2 * channels} + c] = r;
    }}
    """

    coef_shape = (3 * channels,)
    partial_shape = (2 * parts,)
    eval_src = f"""
                {coefficients}
                {_elementwise("batch_norm_eval_apply",
                              "const in0_type* x, const float* coef, out0_type* y",
                              apply_body, apply_v4, total, spatial, channels, vector)}
                batch_norm_eval_coefficients<<<{_per_channel(channels)}>>>(
                    in1_p, in2_p, in3_p, in4_p, out1_p);
                {_launch("batch_norm_eval_apply", "in0_p, out1_p, out0_p",
                         ("in0_p", "out0_p"), total, vector)}
                CHECK(0 == cudaGetLastError());
                """

    grad_src = f"""
                {coefficients}
                __global__ static void batch_norm_eval_backward_sums(
                        const in0_type* grad_y, const in5_type* x,
                        const float* coef, const in3_type* mean, float* partial) {{
                    typedef cub::BlockReduce<JtBnPair, {_THREADS}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    float center = static_cast<float>(mean[blockIdx.x]);
                    float r = coef[{2 * channels} + blockIdx.x];
                    JtBnPair local{{0.0f, 0.0f}};
                    {_channel_loop(channels, spatial, count, per_segment, '''
                        float dy = static_cast<float>(grad_y[index]);
                        local.a += dy * (static_cast<float>(x[index]) - center) * r;
                        local.b += dy;
                    ''')}
                    JtBnPair total = BlockReduce(storage).Reduce(local, JtBnPairSum());
                    if (threadIdx.x == 0) {{
                        int slot = blockIdx.y * {channels} + channel;
                        partial[slot] = total.a;
                        partial[{parts} + slot] = total.b;
                    }}
                }}
                __global__ static void batch_norm_eval_backward_finish(
                        const float* partial, out1_type* grad_weight,
                        out2_type* grad_bias) {{
                    int c = blockIdx.x * blockDim.x + threadIdx.x;
                    if (c >= {channels}) return;
                    float gw = 0.0f, gb = 0.0f;
                    for (int s = 0; s < {segments}; s++) {{
                        gw += partial[s * {channels} + c];
                        gb += partial[{parts} + s * {channels} + c];
                    }}
                    grad_weight[c] = out1_type(gw);
                    grad_bias[c] = out2_type(gb);
                }}
                {_elementwise("batch_norm_eval_backward_apply",
                              "const in0_type* grad_y, const float* coef, out0_type* grad_x",
                              grad_body, grad_v4, total, spatial, channels, vector)}
                batch_norm_eval_coefficients<<<{_per_channel(channels)}>>>(
                    in1_p, in2_p, in3_p, in4_p, out4_p);
                batch_norm_eval_backward_sums<<<dim3({channels}, {segments}), {_THREADS}>>>(
                    in0_p, in5_p, out4_p, in3_p, out3_p);
                batch_norm_eval_backward_finish<<<{_per_channel(channels)}>>>(
                    out3_p, out1_p, out2_p);
                {_launch("batch_norm_eval_backward_apply", "in0_p, out4_p, out0_p",
                         ("in0_p", "out0_p"), total, vector)}
                CHECK(0 == cudaGetLastError());
                """

    class BatchNormEvalCUDA(jt.Function):
        def execute(self, x, weight, bias, running_mean, running_var):
            y, coef = jt.code(
                (x.shape, coef_shape), (x.dtype, "float32"),
                [x, weight, bias, running_mean, running_var],
                cuda_src=eval_src,
            )
            self.saved = x, weight, bias, running_mean, running_var
            return y

        def grad(self, grad_y):
            x, weight, bias, running_mean, running_var = self.saved
            w_shape, w_dtype = weight.shape, weight.dtype
            grad_x, grad_weight, grad_bias, partial, coef = jt.code(
                (grad_y.shape, w_shape, w_shape, partial_shape, coef_shape),
                (grad_y.dtype, w_dtype, w_dtype, "float32", "float32"),
                [grad_y, weight, bias, running_mean, running_var, x],
                cuda_header=header, cuda_src=grad_src,
            )
            return grad_x, grad_weight, grad_bias, None, None

    return BatchNormEvalCUDA


def _supports_batch_norm_eval(x, weight, bias, running_mean, running_var, eps):
    if not (isinstance(x, jt.Var) and isinstance(running_mean, jt.Var)
            and isinstance(running_var, jt.Var)
            and _output_requires_grad(x, weight, bias, running_mean, running_var)
            and _supports_batch_norm_training(x, weight, bias, eps)):
        return False
    channels = x.shape[1]
    return running_mean.numel() == channels and running_var.numel() == channels


@optional_kernel("nn.batch_norm.eval", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("float32",),
                 supports=_supports_batch_norm_eval)
def _batch_norm_eval_cuda(x, weight, bias, running_mean, running_var, eps):
    # The kernel indexes channels as NCHW. A channels-last view is left to the
    # elementwise form, which keeps its layout; copying it dense here would
    # undo it for the next convolution too.
    if not x._storage_is_contiguous() or x._storage_offset():
        return None
    n, c = x.shape[0], x.shape[1]
    spatial = _spatial_size(x.shape)
    cls = _batch_norm_eval_cuda_cls(n, c, spatial, float(eps),
                                    _vector(_dtype_name(x.dtype), spatial))
    return cls.apply(x, weight, bias, running_mean, running_var)
