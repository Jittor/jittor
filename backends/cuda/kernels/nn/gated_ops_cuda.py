"""CUDA inference kernels for squared ReLU and fused gated RMSNorm."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_ACT_TO_CODE = {
    "none": 0,
    "silu": 1,
    "gelu": 2,
    "relu": 3,
    "sigmoid": 4,
}

_GATED_OPS_HEADER = r"""
#include <math.h>
#include <stdint.h>

namespace jt_gated_ops {

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T block_reduce_sum_256(T val, T* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem_warps[warp] = val;
    }
    __syncthreads();
    T total = static_cast<T>(0);
    if (warp == 0) {
        total = (lane < 8) ? smem_warps[lane] : static_cast<T>(0);
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem_warps[0] = total;
        }
    }
    __syncthreads();
    const T result = smem_warps[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ int block_reduce_or_256(int val, int* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    int v = val ? 1 : 0;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v |= __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    int total = 0;
    if (warp == 0) {
        total = (lane < 8) ? smem_warps[lane] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total |= __shfl_down_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) {
            smem_warps[0] = total;
        }
    }
    __syncthreads();
    const int result = smem_warps[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ double block_reduce_max_256(double val, double* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    if (lane == 0) {
        smem_warps[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? smem_warps[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v = fmax(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
        if (lane == 0) {
            smem_warps[0] = v;
        }
    }
    __syncthreads();
    const double result = smem_warps[0];
    __syncthreads();
    return result;
}

template <int ACT_KIND>
__device__ __forceinline__ float apply_gate_act_f(float g) {
    if (ACT_KIND == 0) {
        return g;
    }
    if (ACT_KIND == 1) {
        if (isnan(g)) return g;
        if (g >= 0.0f) return g / (1.0f + expf(-g));
        const float e = expf(g);
        return (e == 0.0f) ? 0.0f : (g * e) / (1.0f + e);
    }
    if (ACT_KIND == 2) {
        if (isnan(g)) return g;
        if (isinf(g)) return (g < 0.0f) ? 0.0f : g;
        if (g >= 0.0f) {
            return 0.5f * g * (1.0f + erff(g * 0.70710678118654752440f));
        }
        const float c = erfcf(-g * 0.70710678118654752440f);
        return (c == 0.0f) ? 0.0f : (0.5f * g * c);
    }
    if (ACT_KIND == 3) {
        return (g <= 0.0f) ? 0.0f : g;
    }
    if (isnan(g)) return g;
    if (g >= 0.0f) return 1.0f / (1.0f + expf(-g));
    const float e = expf(g);
    return e / (1.0f + e);
}

template <int ACT_KIND>
__device__ __forceinline__ double apply_gate_act_d(double g) {
    if (ACT_KIND == 0) {
        return g;
    }
    if (ACT_KIND == 1) {
        if (isnan(g)) return g;
        if (g >= 0.0) return g / (1.0 + exp(-g));
        const double e = exp(g);
        return (e == 0.0) ? 0.0 : (g * e) / (1.0 + e);
    }
    if (ACT_KIND == 2) {
        if (isnan(g)) return g;
        if (isinf(g)) return (g < 0.0) ? 0.0 : g;
        if (g >= -6.5) {
            return 0.5 * g * (1.0 + erf(g * 0.70710678118654752440));
        }
        if (g <= -39.0) {
            return 0.0;
        }
        const double g2 = g * g;
        const double inv_g2 = 1.0 / g2;
        const double asym = 1.0 + inv_g2 * (-1.0 + inv_g2 * (3.0 + inv_g2 * (-15.0 + inv_g2 * 105.0)));
        return (-0.39894228040143267794) * asym * exp(-0.5 * g2);
    }
    if (ACT_KIND == 3) {
        return (g <= 0.0) ? 0.0 : g;
    }
    if (isnan(g)) return g;
    if (g >= 0.0) return 1.0 / (1.0 + exp(-g));
    const double e = exp(g);
    return e / (1.0 + e);
}

template <typename ValT>
__global__ void relu2_kernel(
        const ValT* __restrict__ x,
        ValT* __restrict__ out,
        int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                     + static_cast<int64_t>(threadIdx.x);
         i < n; i += stride) {
        const float v = static_cast<float>(x[i]);
        const float r = (v <= 0.0f) ? 0.0f : v;
        out[i] = static_cast<ValT>(r * r);
    }
}

template <typename ValT, typename WtT, typename GateT, int ACT_KIND,
          bool HAS_WEIGHT, bool NORM_BEFORE_GATE>
__global__ void gated_rms_norm_kernel(
        const ValT* __restrict__ x,
        const WtT* __restrict__ weight,
        const GateT* __restrict__ gate,
        ValT* __restrict__ out,
        int64_t total_rows,
        int64_t hidden,
        double eps_d,
        double offset_d) {
    __shared__ float smem_f[8];
    __shared__ double smem_d[8];
    __shared__ int smem_i[8];
    const bool param_extreme = ((eps_d != 0.0) && (eps_d < 1e-30 || eps_d > 1e30))
                               || ((offset_d != 0.0) && (fabs(offset_d) < 1e-30 || fabs(offset_d) > 1e30));
    const float eps_f = static_cast<float>(eps_d);

    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < total_rows; row += static_cast<int64_t>(gridDim.x)) {
        const ValT* x_row = x + row * hidden;
        const GateT* g_row = gate + row * hidden;
        ValT* o_row = out + row * hidden;

        float local_sq = 0.0f;
        int local_need_d = param_extreme ? 1 : 0;
        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < hidden; d += static_cast<int64_t>(blockDim.x)) {
            const float xf = static_cast<float>(x_row[d]);
            const float gf = static_cast<float>(g_row[d]);
            if ((ACT_KIND == 2 && gf < -5.0f && isfinite(gf))
                    || ((ACT_KIND == 1 || ACT_KIND == 4) && gf < -40.0f && isfinite(gf))
                    || fabsf(xf) > 1e15f || (xf != 0.0f && fabsf(xf) < 1e-15f)
                    || fabsf(gf) > 1e15f || (gf != 0.0f && fabsf(gf) < 1e-15f)) {
                local_need_d = 1;
            }
            float v = xf;
            if (!NORM_BEFORE_GATE) {
                v *= apply_gate_act_f<ACT_KIND>(gf);
            }
            local_sq = fmaf(v, v, local_sq);
        }
        const float total_sq = block_reduce_sum_256(local_sq, smem_f);
        const int row_flag_d = block_reduce_or_256(local_need_d, smem_i);
        const bool use_double = (row_flag_d != 0)
            || (!isnan(total_sq) && (total_sq < 1e-30f || total_sq > 1e30f));

        double inv_rms_d = 0.0;
        double scale_d = 1.0;
        double rms_scaled_d = 1.0;
        bool use_scaled_d = false;
        float inv_rms_f = 0.0f;
        if (use_double) {
            double local_max_d = 0.0;
            int local_nan_d = 0;
            for (int64_t d = static_cast<int64_t>(threadIdx.x);
                 d < hidden; d += static_cast<int64_t>(blockDim.x)) {
                double vd = static_cast<double>(static_cast<float>(x_row[d]));
                if (!NORM_BEFORE_GATE) {
                    vd *= apply_gate_act_d<ACT_KIND>(static_cast<double>(static_cast<float>(g_row[d])));
                }
                if (isnan(vd)) {
                    local_nan_d = 1;
                } else {
                    local_max_d = fmax(local_max_d, fabs(vd));
                }
            }
            const int row_nan_d = block_reduce_or_256(local_nan_d, smem_i);
            const double row_max_d = block_reduce_max_256(local_max_d, smem_d);
            const double sqrt_eps_d = (eps_d > 0.0) ? sqrt(eps_d) : 0.0;
            scale_d = (sqrt_eps_d > 0.0) ? fmax(row_max_d, sqrt_eps_d) : row_max_d;
            use_scaled_d = (row_nan_d == 0) && isfinite(row_max_d) && (scale_d > 0.0);
            if (use_scaled_d) {
                double local_sq_d = 0.0;
                for (int64_t d = static_cast<int64_t>(threadIdx.x);
                     d < hidden; d += static_cast<int64_t>(blockDim.x)) {
                    double vd = static_cast<double>(static_cast<float>(x_row[d]));
                    if (!NORM_BEFORE_GATE) {
                        vd *= apply_gate_act_d<ACT_KIND>(static_cast<double>(static_cast<float>(g_row[d])));
                    }
                    const double sd = vd / scale_d;
                    local_sq_d = fma(sd, sd, local_sq_d);
                }
                const double total_sq_d = block_reduce_sum_256(local_sq_d, smem_d);
                const double eps_ratio_d = (sqrt_eps_d > 0.0) ? (sqrt_eps_d / scale_d) : 0.0;
                rms_scaled_d = sqrt(total_sq_d / static_cast<double>(hidden) + eps_ratio_d * eps_ratio_d);
            } else {
                double local_sq_d = 0.0;
                for (int64_t d = static_cast<int64_t>(threadIdx.x);
                     d < hidden; d += static_cast<int64_t>(blockDim.x)) {
                    double vd = static_cast<double>(static_cast<float>(x_row[d]));
                    if (!NORM_BEFORE_GATE) {
                        vd *= apply_gate_act_d<ACT_KIND>(static_cast<double>(static_cast<float>(g_row[d])));
                    }
                    local_sq_d = fma(vd, vd, local_sq_d);
                }
                const double total_sq_d = block_reduce_sum_256(local_sq_d, smem_d);
                inv_rms_d = 1.0 / sqrt(total_sq_d / static_cast<double>(hidden) + eps_d);
            }
        } else {
            inv_rms_f = rsqrtf(total_sq / static_cast<float>(hidden) + eps_f);
        }

        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < hidden; d += static_cast<int64_t>(blockDim.x)) {
            const float xv = static_cast<float>(x_row[d]);
            const float gv_raw = static_cast<float>(g_row[d]);
            float y;
            if (use_double) {
                const double xd = static_cast<double>(xv);
                const double gd = apply_gate_act_d<ACT_KIND>(static_cast<double>(gv_raw));
                double yd = use_scaled_d
                    ? (NORM_BEFORE_GATE ? ((xd / scale_d) / rms_scaled_d) : (((xd * gd) / scale_d) / rms_scaled_d))
                    : (NORM_BEFORE_GATE ? (xd * inv_rms_d) : ((xd * gd) * inv_rms_d));
                if (HAS_WEIGHT) {
                    yd *= (static_cast<double>(static_cast<float>(weight[d])) + offset_d);
                }
                if (NORM_BEFORE_GATE) {
                    yd *= gd;
                }
                y = static_cast<float>(yd);
            } else {
                const float gv = apply_gate_act_f<ACT_KIND>(gv_raw);
                double yd = NORM_BEFORE_GATE
                    ? (static_cast<double>(xv) * static_cast<double>(inv_rms_f))
                    : ((static_cast<double>(xv) * static_cast<double>(gv)) * static_cast<double>(inv_rms_f));
                if (HAS_WEIGHT) {
                    yd *= (static_cast<double>(static_cast<float>(weight[d])) + offset_d);
                }
                if (NORM_BEFORE_GATE) {
                    yd *= static_cast<double>(gv);
                }
                y = static_cast<float>(yd);
            }
            o_row[d] = static_cast<ValT>(y);
        }
    }
}

}  // namespace jt_gated_ops
"""


def _cuda_placement_ok(*tensors):
    dev_id = None
    for tensor in tensors:
        if not isinstance(tensor, jt.Var):
            return False
        placement = getattr(tensor, "placement_backend", -1)
        if placement not in (-1, 1):
            return False
        did = getattr(tensor, "device_id", -1)
        if did >= 0:
            if dev_id is None:
                dev_id = did
            elif dev_id != did:
                return False
    return True


def _ensure_contiguous(tensor):
    return tensor if tensor._storage_is_contiguous() else tensor.contiguous()


@optional_kernel(
    "nn.relu2.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32"},
)
def _relu2_cuda(x):
    if not _cuda_placement_ok(x):
        return None
    if _output_requires_grad(x):
        return None
    if _jittor_dtype_name(x.dtype) not in _FLOAT_DTYPES:
        return None

    x_shape = tuple(int(s) for s in x.shape)
    total = 1
    for dim in x_shape:
        total *= dim
    if total <= 0 or total * 8 > 0x7FFFFFFFFFFFFFFF:
        return None

    x = _ensure_contiguous(x).reshape((total,))
    cuda_src = cached_source(
        r"""
        const int64_t n = out0->num;
        const int threads = 256;
        int64_t blocks = (n > 0) ? ((n - 1) / threads + 1) : 0;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_gated_ops::relu2_kernel<in0_type><<<static_cast<int>(blocks), threads>>>(
                in0_p, out0_p, n);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {},
    )
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        out = jt.code(
            (total,),
            x.dtype,
            [x],
            cuda_header=_GATED_OPS_HEADER,
            cuda_src=cuda_src,
        ).reshape(x_shape)
    return _stop_grad_outputs(out)


@optional_kernel(
    "nn.gated_rms_norm.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32"},
)
def _gated_rms_norm_cuda(
    x,
    weight,
    gate,
    *,
    eps=1e-6,
    activation="silu",
    norm_before_gate=True,
    weight_offset=0.0,
):
    tensors = [x, gate] if weight is None else [x, weight, gate]
    if not _cuda_placement_ok(*tensors):
        return None
    if _output_requires_grad(*tensors):
        return None
    for tensor in tensors:
        if _jittor_dtype_name(tensor.dtype) not in _FLOAT_DTYPES:
            return None
    act_code = _ACT_TO_CODE.get(activation)
    if act_code is None:
        return None

    x_shape = tuple(int(s) for s in x.shape)
    if not x_shape:
        return None
    hidden = x_shape[-1]
    total_rows = 1
    for dim in x_shape[:-1]:
        total_rows *= dim
    if total_rows <= 0 or hidden <= 0 or total_rows * hidden * 8 > 0x7FFFFFFFFFFFFFFF:
        return None

    x = _ensure_contiguous(x).reshape((total_rows, hidden))
    gate = _ensure_contiguous(gate).reshape((total_rows, hidden))
    has_w = weight is not None
    if has_w:
        weight = _ensure_contiguous(weight)
        inputs = [x, weight, gate]
        w_t, w_p = "in1_type", "in1_p"
        g_t, g_p = "in2_type", "in2_p"
    else:
        inputs = [x, gate]
        w_t, w_p = "float", "static_cast<const float*>(nullptr)"
        g_t, g_p = "in1_type", "in1_p"

    cuda_src = cached_source(
        r"""
        const int64_t total_rows = out0->shape[0];
        const int64_t hidden = out0->shape[1];
        const double eps_d = static_cast<double>(data["eps"]);
        const double offset_d = static_cast<double>(data["weight_offset"]);
        int64_t blocks = total_rows;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_gated_ops::gated_rms_norm_kernel<
                in0_type, %(w_t)s, %(g_t)s, %(act_code)d, %(has_w)s, %(norm_before_gate)s>
                <<<static_cast<int>(blocks), 256>>>(
                    in0_p, %(w_p)s, %(g_p)s, out0_p,
                    total_rows, hidden, eps_d, offset_d);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {
            "w_t": w_t,
            "w_p": w_p,
            "g_t": g_t,
            "g_p": g_p,
            "act_code": act_code,
            "has_w": "true" if has_w else "false",
            "norm_before_gate": "true" if norm_before_gate else "false",
        },
    )
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        out = jt.code(
            (total_rows, hidden),
            x.dtype,
            inputs,
            cuda_header=_GATED_OPS_HEADER,
            cuda_src=cuda_src,
            data={
                "eps": float(eps),
                "weight_offset": float(weight_offset),
            },
        ).reshape(x_shape)
    return _stop_grad_outputs(out)
