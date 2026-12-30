"""Private CUDA inference kernels for gated activations."""
import math
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source


def _silu_and_mul_supported(x):
    if not isinstance(x, jt.Var):
        return False
    if _output_requires_grad(x):
        return False
    if _jittor_dtype_name(x.dtype) not in ("float16", "bfloat16", "float32"):
        return False
    try:
        shape = tuple(int(size) for size in x.shape)
    except Exception:
        return False
    return bool(shape) and all(size > 0 for size in shape) and shape[-1] % 2 == 0


@optional_kernel("nn.silu_and_mul", ("cuda", "rocm_legacy", "corex_legacy"),
                 supports=_silu_and_mul_supported)
def _silu_and_mul_cuda(x):
    """Return fused ``silu(x[..., :d]) * x[..., d:]`` for CUDA inference."""
    shape = tuple(int(size) for size in x.shape)
    gated_size = shape[-1] // 2
    return _silu_and_mul_rows(x, shape[:-1] + (gated_size,), gated_size, shape[-1], 0)


def _silu_and_mul_rows(x, output_shape, gated_size, pitch, offset, *, value=None, gelu=False):
    activation = ("(0.5f * gate) * (1.0f + tanhf(0.7978845608028654f * "
                  "(gate + 0.044715f * (gate * gate * gate))))" if gelu
                  else "gate / (1.0f + expf(-gate))")
    value_ptr = "in1_p" if value is not None else "nullptr"
    name = "gelu_and_mul" if gelu else "silu_and_mul"
    cuda_src = cached_source(r"""
    __global__ static void %(name)s_vec16(
            const in0_type* __restrict__ x, const in0_type* __restrict__ value,
            out0_type* __restrict__ y,
            int64_t total_vecs) {
        constexpr int VEC = 16 / sizeof(in0_type);
        constexpr int GATED_VECS = %(gated_size)d / VEC;
        constexpr int INPUT_VECS = %(input_size)d / VEC;
        const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
        uint4* __restrict__ yv = reinterpret_cast<uint4*>(y);
        int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        int64_t stride = (int64_t)blockDim.x * gridDim.x;
        for (; index < total_vecs; index += stride) {
            int64_t row = index / GATED_VECS;
            int col = (int)(index - row * GATED_VECS);
            int64_t base = row * INPUT_VECS + col + %(offset)dLL / VEC;
            uint4 g_raw = xv[base];
            uint4 v_raw = %(separate)d ? reinterpret_cast<const uint4*>(value)[index]
                                       : xv[base + GATED_VECS];
            uint4 out_raw;
            const in0_type* ge = reinterpret_cast<const in0_type*>(&g_raw);
            const in0_type* ve = reinterpret_cast<const in0_type*>(&v_raw);
            out0_type* oe = reinterpret_cast<out0_type*>(&out_raw);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                float gate = static_cast<float>(ge[k]);
                float value = static_cast<float>(ve[k]);
                float activated = static_cast<float>(
                    in0_type(%(activation)s));
                oe[k] = out0_type(activated * value);
            }
            yv[index] = out_raw;
        }
    }
    __global__ static void %(name)s(
            const in0_type* __restrict__ x, const in0_type* __restrict__ value,
            out0_type* __restrict__ y, int64_t total) {
        int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        int64_t stride = (int64_t)blockDim.x * gridDim.x;
        for (; index < total; index += stride) {
            int dim = (int)(index %% %(gated_size)d);
            int64_t row = index / %(gated_size)d;
            int64_t input_base = row * %(input_size)d + %(offset)dLL;
            float gate = static_cast<float>(x[input_base + dim]);
            float other = static_cast<float>(
                %(separate)d ? value[index] : x[input_base + %(gated_size)d + dim]);
            // Preserve the public SiLU dtype boundary before gating, as
            // silu(x[..., :d]) * x[..., d:] does without this fusion.
            float activated = static_cast<float>(
                in0_type(%(activation)s));
            y[index] = out0_type(activated * other);
        }
    }
    int64_t total = out0->num;
    int threads = 256;
    constexpr int VEC = 16 / sizeof(in0_type);
    if (total && VEC > 1 && (%(gated_size)d %% VEC == 0)
            && (%(input_size)d %% VEC == 0) && (%(offset)d %% VEC == 0)
            && ((((size_t)in0_p | (size_t)%(value_ptr)s | (size_t)out0_p) & 15) == 0)) {
        int64_t total_vecs = total / VEC;
        int blocks = (int)((total_vecs + threads - 1) / threads);
        if (blocks > 4096) blocks = 4096;
        %(name)s_vec16<<<blocks, threads>>>(in0_p, %(value_ptr)s, out0_p, total_vecs);
    } else if (total) {
        int blocks = (int)((total + threads - 1) / threads);
        if (blocks > 4096) blocks = 4096;
        %(name)s<<<blocks, threads>>>(in0_p, %(value_ptr)s, out0_p, total);
    }
    CHECK(0 == cudaGetLastError());
    """, {
        "gated_size": gated_size,
        "input_size": pitch,
        "offset": offset,
        "name": name,
        "activation": activation,
        "value_ptr": value_ptr,
        "separate": value is not None,
    })
    return _stop_grad_outputs(
        jt.code(output_shape, x.dtype, [x] if value is None else [x, value], cuda_src=cuda_src))


@optional_kernel("nn.silu_and_mul.split", "cuda")
def _silu_and_mul_split_cuda(gate, value):
    """Consume two adjacent equal-width slices of a pitched CUDA matrix."""
    operands = _adjacent_gate_slices(gate, value)
    if operands is not None:
        return _silu_and_mul_rows(*operands)
    return None


def _adjacent_gate_slices(gate, value):
    if _output_requires_grad(gate, value) or jt.flags.amp_reg:
        return None
    shape = tuple(gate.shape)
    if (len(shape) < 2 or shape != tuple(value.shape) or any(n <= 0 for n in shape)
            or gate.dtype != value.dtype
            or _jittor_dtype_name(gate.dtype) not in ("float16", "bfloat16")
            or gate._storage_is_contiguous() or value._storage_is_contiguous()):
        return None
    # A common live view owner makes the offsets comparable.
    owner = gate._view_base_object()
    other = value._view_base_object()
    if owner is None or other is None or owner.var_ptr != other.var_ptr:
        return None
    strides = tuple(gate._storage_strides())
    if strides != tuple(value._storage_strides()) or strides[-1] != 1:
        return None
    width = shape[-1]
    if value._storage_offset() - gate._storage_offset() != width:
        return None

    from .fused_attention_f32_cuda import _dense_storage_layout

    layout = _dense_storage_layout(gate)
    if layout is None:
        return None
    base, _, offset = layout
    offset_end = offset + sum((n - 1) * s for n, s in zip(shape, strides)) + width
    if offset_end >= int(base.numel()):
        return None
    pitch = None
    rows = 1
    for dim, stride in reversed(tuple(zip(shape[:-1], strides[:-1]))):
        if dim > 1:
            if pitch is None:
                pitch = stride
            if stride != pitch * rows:
                return None
        rows *= dim
    if pitch is None or pitch < 2 * width:
        return None
    return base, shape, width, pitch, offset


@optional_kernel("nn.gelu_and_mul.inference", "cuda")
def _gelu_and_mul_cuda(gate, value, *, dense_gate):
    if (_output_requires_grad(gate, value) or jt.flags.amp_reg
            or gate.dtype != value.dtype or tuple(gate.shape) != tuple(value.shape)
            or _jittor_dtype_name(gate.dtype) not in ("float16", "bfloat16")
            or not gate.numel()):
        return None
    original_gate = gate._input(0) if gate._is_pending_contiguous() else gate
    original_value = value._input(0) if value._is_pending_contiguous() else value
    operands = _adjacent_gate_slices(original_gate, original_value)
    if operands is not None:
        return _silu_and_mul_rows(*operands, gelu=True)
    if dense_gate and gate._storage_is_contiguous() and value._storage_is_contiguous():
        from jittor.nn.functional._parallel_linear import observe_gated_projections

        observe_gated_projections(gate, value)
        width = gate.shape[-1]
        return _silu_and_mul_rows(gate, gate.shape, width, width, 0, value=value, gelu=True)
    return None


_FP32_MAX = 3.4028234663852886e38


def _valid_fp32_scalar(value, *, non_negative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    val = float(value)
    if not math.isfinite(val) or abs(val) > _FP32_MAX:
        return False
    if non_negative and val < 0.0:
        return False
    return True


def _autocast_blocked(x):
    amp_reg = getattr(jt.flags, "amp_reg", 0)
    active = bool(amp_reg and (amp_reg & (jt.amp_flags.prefer16 | jt.amp_flags.prefer_bfloat16)))
    if not active:
        probe = getattr(jt, "is_autocast_enabled", None)
        if callable(probe):
            try:
                active = bool(probe())
            except Exception:
                active = True
    if not active:
        return False
    return _jittor_dtype_name(x.dtype) != "float32"


def _silu_and_mul_with_clamp_supported(x, limit, alpha=1.0, beta=0.0):
    if not _silu_and_mul_supported(x):
        return False
    if _autocast_blocked(x):
        return False
    return (
        _valid_fp32_scalar(limit, non_negative=True)
        and _valid_fp32_scalar(alpha)
        and _valid_fp32_scalar(beta)
    )


_SILU_AND_MUL_WITH_CLAMP_SRC = r"""
__device__ __forceinline__ float _clamp_upper_nan(float v, float hi) {
    return isnan(v) ? v : (v > hi ? hi : v);
}
__device__ __forceinline__ float _clamp_sym_nan(float v, float hi) {
    return isnan(v) ? v : (v > hi ? hi : (v < -hi ? -hi : v));
}
__global__ static void silu_and_mul_with_clamp_vec16(
        const in0_type* __restrict__ x,
        out0_type* __restrict__ y,
        int64_t total_vecs,
        int64_t gated_vecs,
        float limit,
        float alpha,
        float beta) {
    constexpr int VEC = 16 / sizeof(in0_type);
    const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
    uint4* __restrict__ yv = reinterpret_cast<uint4*>(y);
    const int64_t input_vecs = 2 * gated_vecs;
    int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (; index < total_vecs; index += stride) {
        const int64_t row = index / gated_vecs;
        const int64_t col = index - row * gated_vecs;
        const int64_t base = row * input_vecs + col;
        uint4 g_raw = xv[base];
        uint4 u_raw = xv[base + gated_vecs];
        uint4 out_raw;
        const in0_type* ge = reinterpret_cast<const in0_type*>(&g_raw);
        const in0_type* ue = reinterpret_cast<const in0_type*>(&u_raw);
        out0_type* oe = reinterpret_cast<out0_type*>(&out_raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            float g = _clamp_upper_nan(static_cast<float>(ge[k]), limit);
            g = static_cast<float>(in0_type(g));
            float u = _clamp_sym_nan(static_cast<float>(ue[k]), limit);
            float act = static_cast<float>(in0_type(g / (1.0f + expf(-g * alpha))));
            oe[k] = out0_type(act * (u + beta));
        }
        yv[index] = out_raw;
    }
}
__global__ static void silu_and_mul_with_clamp_scalar(
        const in0_type* __restrict__ x,
        out0_type* __restrict__ y,
        int64_t total,
        int64_t gated_size,
        float limit,
        float alpha,
        float beta) {
    const int64_t input_size = 2 * gated_size;
    int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (; index < total; index += stride) {
        const int64_t row = index / gated_size;
        const int64_t col = index - row * gated_size;
        const int64_t base = row * input_size + col;
        float g = _clamp_upper_nan(static_cast<float>(x[base]), limit);
        g = static_cast<float>(in0_type(g));
        float u = _clamp_sym_nan(static_cast<float>(x[base + gated_size]), limit);
        float act = static_cast<float>(in0_type(g / (1.0f + expf(-g * alpha))));
        y[index] = out0_type(act * (u + beta));
    }
}
const int64_t total = out0->num;
const int64_t gated_size = out0->shape[out0->shape.size() - 1];
const float limit = static_cast<float>(data["limit"]);
const float alpha = static_cast<float>(data["alpha"]);
const float beta = static_cast<float>(data["beta"]);
const int threads = 256;
constexpr int VEC = 16 / sizeof(in0_type);
if (total > 0 && gated_size > 0) {
    if (VEC > 1 && (gated_size % VEC == 0)
            && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {
        const int64_t total_vecs = total / VEC;
        const int64_t raw_blocks = (total_vecs + threads - 1) / threads;
        const unsigned blocks = static_cast<unsigned>(raw_blocks < 4096LL ? raw_blocks : 4096LL);
        silu_and_mul_with_clamp_vec16<<<blocks, threads>>>(
            in0_p, out0_p, total_vecs, gated_size / VEC, limit, alpha, beta);
    } else {
        const int64_t raw_blocks = (total + threads - 1) / threads;
        const unsigned blocks = static_cast<unsigned>(raw_blocks < 4096LL ? raw_blocks : 4096LL);
        silu_and_mul_with_clamp_scalar<<<blocks, threads>>>(
            in0_p, out0_p, total, gated_size, limit, alpha, beta);
    }
}
CHECK(0 == cudaGetLastError());
"""


@optional_kernel("nn.silu_and_mul_with_clamp.inference", "cuda",
                 supports=_silu_and_mul_with_clamp_supported)
def _silu_and_mul_with_clamp_cuda(x, limit, alpha=1.0, beta=0.0):
    """Fused CUDA inference kernel for clamped split-half SwiGLU."""
    shape = tuple(int(size) for size in x.shape)
    output_shape = shape[:-1] + (shape[-1] // 2,)
    return _stop_grad_outputs(jt.code(
        output_shape,
        x.dtype,
        [x],
        cuda_src=_SILU_AND_MUL_WITH_CLAMP_SRC,
        data={"limit": float(limit), "alpha": float(alpha), "beta": float(beta)},
        backend="cuda",
    ))


def _swiglu_oai_supported(x, alpha=1.702, limit=7.0):
    if not _silu_and_mul_supported(x):
        return False
    if _autocast_blocked(x):
        return False
    return (
        _valid_fp32_scalar(alpha)
        and _valid_fp32_scalar(limit, non_negative=True)
    )


_SWIGLU_OAI_SRC = r"""
__device__ __forceinline__ float _clamp_upper_nan(float v, float hi) {
    return isnan(v) ? v : (v > hi ? hi : v);
}
__device__ __forceinline__ float _clamp_sym_nan(float v, float hi) {
    return isnan(v) ? v : (v > hi ? hi : (v < -hi ? -hi : v));
}
__global__ static void swiglu_oai_vec16(
        const in0_type* __restrict__ x,
        out0_type* __restrict__ y,
        int64_t total_vecs,
        float alpha,
        float limit) {
    constexpr int VEC = 16 / sizeof(in0_type);
    constexpr int HALF_VEC = VEC / 2;
    const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
    uint4* __restrict__ yv = reinterpret_cast<uint4*>(y);
    int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (; index < total_vecs; index += stride) {
        uint4 lo_raw = xv[2 * index];
        uint4 hi_raw = xv[2 * index + 1];
        uint4 out_raw;
        const in0_type* lo = reinterpret_cast<const in0_type*>(&lo_raw);
        const in0_type* hi = reinterpret_cast<const in0_type*>(&hi_raw);
        out0_type* oe = reinterpret_cast<out0_type*>(&out_raw);
        #pragma unroll
        for (int k = 0; k < HALF_VEC; ++k) {
            float g = _clamp_upper_nan(static_cast<float>(lo[2 * k]), limit);
            float u = _clamp_sym_nan(static_cast<float>(lo[2 * k + 1]), limit);
            oe[k] = out0_type(((u + 1.0f) * g) / (1.0f + expf(-g * alpha)));
        }
        #pragma unroll
        for (int k = 0; k < HALF_VEC; ++k) {
            float g = _clamp_upper_nan(static_cast<float>(hi[2 * k]), limit);
            float u = _clamp_sym_nan(static_cast<float>(hi[2 * k + 1]), limit);
            oe[HALF_VEC + k] = out0_type(((u + 1.0f) * g) / (1.0f + expf(-g * alpha)));
        }
        yv[index] = out_raw;
    }
}
__global__ static void swiglu_oai_scalar(
        const in0_type* __restrict__ x,
        out0_type* __restrict__ y,
        int64_t total,
        float alpha,
        float limit) {
    int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (; index < total; index += stride) {
        float g = _clamp_upper_nan(static_cast<float>(x[2 * index]), limit);
        float u = _clamp_sym_nan(static_cast<float>(x[2 * index + 1]), limit);
        y[index] = out0_type(((u + 1.0f) * g) / (1.0f + expf(-g * alpha)));
    }
}
const int64_t total = out0->num;
const float alpha = static_cast<float>(data["alpha"]);
const float limit = static_cast<float>(data["limit"]);
const int threads = 256;
constexpr int VEC = 16 / sizeof(in0_type);
if (total > 0) {
    if (VEC > 1 && (total % VEC == 0)
            && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {
        const int64_t total_vecs = total / VEC;
        const int64_t raw_blocks = (total_vecs + threads - 1) / threads;
        const unsigned blocks = static_cast<unsigned>(raw_blocks < 4096LL ? raw_blocks : 4096LL);
        swiglu_oai_vec16<<<blocks, threads>>>(in0_p, out0_p, total_vecs, alpha, limit);
    } else {
        const int64_t raw_blocks = (total + threads - 1) / threads;
        const unsigned blocks = static_cast<unsigned>(raw_blocks < 4096LL ? raw_blocks : 4096LL);
        swiglu_oai_scalar<<<blocks, threads>>>(in0_p, out0_p, total, alpha, limit);
    }
}
CHECK(0 == cudaGetLastError());
"""


@optional_kernel("nn.swiglu_oai.inference", "cuda",
                 supports=_swiglu_oai_supported)
def _swiglu_oai_cuda(x, alpha=1.702, limit=7.0):
    """Fused CUDA inference kernel for interleaved clamped SwiGLU-OAI."""
    shape = tuple(int(size) for size in x.shape)
    output_shape = shape[:-1] + (shape[-1] // 2,)
    return _stop_grad_outputs(jt.code(
        output_shape,
        x.dtype,
        [x],
        cuda_src=_SWIGLU_OAI_SRC,
        data={"alpha": float(alpha), "limit": float(limit)},
        backend="cuda",
    ))


__all__ = []
