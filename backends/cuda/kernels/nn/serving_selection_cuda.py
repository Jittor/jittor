"""Private CUDA inference kernels for ragged TopK, vocab embedding, INT8 quant, and serving ops."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from .fused_attention_f32_cuda import _view_root

_ALL_DTYPES = {
    "float16", "bfloat16", "float32",
    "int32", "int64", "bool", "uint8", "int8",
}


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    stride = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = stride
        stride *= int(shape[i])
    return tuple(strides)


def _strided_storage_layout(tensor):
    strides = tuple(int(s) for s in tensor._storage_strides())
    shape = tuple(int(s) for s in tensor.shape)
    if 0 in shape or len(strides) != len(shape) or min(strides) < 0:
        return None
    root = _view_root(tensor, training=False)
    if root is None:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + sum((n - 1) * s for n, s in zip(shape, strides))
    if offset < 0 or end >= int(root.numel()):
        return None
    return root.detach(), strides, offset


def _resolve_input_layout(tensor):
    layout = _strided_storage_layout(tensor)
    if layout is not None:
        return layout
    contig = tensor.detach().contiguous()
    return contig, _contiguous_strides(contig.shape), 0


def _same_cuda_device(tensors):
    if any(int(t.placement_backend) not in (-1, 1) for t in tensors):
        return False
    known_devs = {int(t.device_id) for t in tensors if int(t.device_id) >= 0}
    return len(known_devs) <= 1


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


_SERVING_SELECTION_HEADER = r"""
#include <math.h>
#include <stdint.h>

namespace jt_serving_sel {

__device__ __forceinline__ uint32_t ordered_fp32(float v) {
    uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// 4-pass 8-bit radix Top-K selection + exact tie breaking + parallel bitonic sort.
// Templated KeyT handles Linux LP64 jittor::uint64 (unsigned long long) cleanly.
template <typename LenT, typename EndT, typename KeyT,
          bool USE_LENGTHS, bool TWO_D, bool RELATIVE, bool CHECK_BOUNDS>
__global__ void ragged_topk_kernel(
    const float* __restrict__ scores,
    const LenT* __restrict__ starts_or_lens,
    const EndT* __restrict__ ends_ptr,
    int32_t* __restrict__ out_indices,
    KeyT* __restrict__ scratch_keys,
    int32_t* __restrict__ err_flag,
    int64_t rows,
    int64_t cols,
    int32_t k,
    int32_t sort_n,
    int32_t next_n,
    int32_t pad_value,
    int64_t sc_off, int64_t sc_s0, int64_t sc_s1) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_hist[256];
    __shared__ int64_t s_begin;
    __shared__ int64_t s_length;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_strict_count;
    __shared__ uint32_t s_tie_limit;
    __shared__ uint32_t s_write_pos;
    __shared__ uint32_t s_tie_written;
    __shared__ uint32_t s_scan[256];
    __shared__ int32_t s_bad;

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows; row += gridDim.x) {
        if (tid == 0) {
            int64_t b = 0;
            int64_t e = 0;
            if (USE_LENGTHS) {
                if (TWO_D) {
                    e = static_cast<int64_t>(starts_or_lens[row]);
                    if (e < 0) e = 0;
                } else {
                    int64_t raw_len = static_cast<int64_t>(starts_or_lens[row / next_n]);
                    if (raw_len <= 0) {
                        e = 0;
                    } else {
                        e = raw_len - static_cast<int64_t>(next_n) + (row % next_n) + 1;
                        if (e < 0) e = 0;
                    }
                }
            } else {
                b = static_cast<int64_t>(starts_or_lens[row]);
                e = static_cast<int64_t>(ends_ptr[row]);
            }
            s_bad = 0;
            if (CHECK_BOUNDS && (b < 0 || e < b || e > cols)) {
                s_bad = 1;
            }
            int64_t bc = (b < 0) ? 0 : ((b > cols) ? cols : b);
            int64_t ec = (e < bc) ? bc : ((e > cols) ? cols : e);
            s_begin = bc;
            s_length = ec - bc;
        }
        __syncthreads();

        const int64_t begin = s_begin;
        const int64_t length = s_length;
        const bool bad_bounds = (s_bad != 0);
        __syncthreads();

        int32_t* out_row = out_indices + row * k;

        if (CHECK_BOUNDS && bad_bounds) {
            if (tid == 0) atomicOr(err_flag, 1);
            __syncthreads();
            continue;
        }

        if (length <= k) {
            const int32_t base_idx = RELATIVE ? 0 : static_cast<int32_t>(begin);
            for (int32_t i = tid; i < k; i += blockDim.x) {
                out_row[i] = (i < length) ? (base_idx + i) : pad_value;
            }
            __syncthreads();
            continue;
        }

        const int64_t row_base = sc_off + row * sc_s0;
        if (CHECK_BOUNDS) {
            int32_t local_bad = 0;
            for (int64_t c = tid; c < length; c += blockDim.x) {
                float v = scores[row_base + (begin + c) * sc_s1];
                if (!isfinite(v)) local_bad = 1;
            }
            s_scan[tid] = static_cast<uint32_t>(local_bad);
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) s_scan[tid] |= s_scan[tid + stride];
                __syncthreads();
            }
            if (tid == 0 && s_scan[0] != 0u) {
                s_bad = 1;
                atomicOr(err_flag, 2);
            }
            __syncthreads();
            const bool bad_score = (s_bad != 0);
            __syncthreads();
            if (bad_score) continue;
        }

        if (tid == 0) {
            s_prefix = 0u;
            s_rem_k = static_cast<uint32_t>(k);
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - 8 * pass);
            const uint32_t mask = (pass == 0) ? 0u : (~((1u << (shift + 8u)) - 1u));
            const uint32_t cur_prefix = s_prefix;
            s_hist[tid] = 0u;
            __syncthreads();

            for (int64_t c = tid; c < length; c += blockDim.x) {
                uint32_t ord = ordered_fp32(scores[row_base + (begin + c) * sc_s1]);
                if ((ord & mask) == cur_prefix) {
                    uint32_t bucket = (ord >> shift) & 0xffu;
                    atomicAdd(&s_hist[bucket], 1u);
                }
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t acc = 0u;
                uint32_t chosen_bucket = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint32_t cnt = s_hist[b];
                    if (acc + cnt >= s_rem_k) {
                        chosen_bucket = static_cast<uint32_t>(b);
                        s_rem_k -= acc;
                        break;
                    }
                    acc += cnt;
                }
                s_prefix = cur_prefix | (chosen_bucket << shift);
            }
            __syncthreads();
        }

        const uint32_t thresh = s_prefix;
        KeyT* keys = scratch_keys + row * sort_n;
        for (int32_t i = tid; i < sort_n; i += blockDim.x) keys[i] = static_cast<KeyT>(0);

        if (tid == 0) {
            s_strict_count = 0u;
            s_write_pos = 0u;
            s_tie_written = 0u;
        }
        __syncthreads();

        for (int64_t c = tid; c < length; c += blockDim.x) {
            uint32_t ord = ordered_fp32(scores[row_base + (begin + c) * sc_s1]);
            if (ord > thresh) {
                uint32_t pos = atomicAdd(&s_write_pos, 1u);
                if (pos < static_cast<uint32_t>(k)) {
                    uint64_t packed = (static_cast<uint64_t>(ord) << 32) |
                                      static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(c));
                    keys[pos] = static_cast<KeyT>(packed);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_strict_count = s_write_pos;
            s_tie_limit = (s_strict_count < static_cast<uint32_t>(k))
                              ? (static_cast<uint32_t>(k) - s_strict_count)
                              : 0u;
        }
        __syncthreads();

        const uint32_t tie_limit = s_tie_limit;
        if (tie_limit > 0u) {
            for (int64_t start = 0; start < length; start += blockDim.x) {
                if (s_tie_written >= tie_limit) break;
                const int64_t c = start + tid;
                uint32_t hit = 0u;
                if (c < length) {
                    uint32_t ord = ordered_fp32(scores[row_base + (begin + c) * sc_s1]);
                    if (ord == thresh) hit = 1u;
                }
                s_scan[tid] = hit;
                __syncthreads();
                for (int stride = 1; stride < 256; stride <<= 1) {
                    uint32_t add = (tid >= stride) ? s_scan[tid - stride] : 0u;
                    __syncthreads();
                    s_scan[tid] += add;
                    __syncthreads();
                }
                if (hit) {
                    uint32_t rank = s_tie_written + s_scan[tid] - 1u;
                    if (rank < tie_limit) {
                        uint32_t pos = s_strict_count + rank;
                        uint64_t packed = (static_cast<uint64_t>(thresh) << 32) |
                                          static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(c));
                        keys[pos] = static_cast<KeyT>(packed);
                    }
                }
                __syncthreads();
                if (tid == 0) s_tie_written += s_scan[255];
                __syncthreads();
            }
        }

        for (int32_t size = 2; size <= sort_n; size <<= 1) {
            for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
                for (int32_t i = tid; i < sort_n; i += blockDim.x) {
                    int32_t ixj = i ^ stride;
                    if (ixj > i) {
                        bool ascending = ((i & size) != 0);
                        uint64_t a = static_cast<uint64_t>(keys[i]);
                        uint64_t b = static_cast<uint64_t>(keys[ixj]);
                        if ((ascending && a > b) || (!ascending && a < b)) {
                            keys[i] = static_cast<KeyT>(b);
                            keys[ixj] = static_cast<KeyT>(a);
                        }
                    }
                }
                __syncthreads();
            }
        }

        const int32_t base_idx = RELATIVE ? 0 : static_cast<int32_t>(begin);
        for (int32_t i = tid; i < k; i += blockDim.x) {
            uint64_t kv = static_cast<uint64_t>(keys[i]);
            uint32_t rel_col = 0xffffffffu - static_cast<uint32_t>(kv & 0xffffffffull);
            out_row[i] = base_idx + static_cast<int32_t>(rel_col);
        }
        __syncthreads();
    }
}

template <typename IdT, typename BitsT>
__global__ void vocab_parallel_embedding_kernel(
    const IdT* __restrict__ ids,
    const BitsT* __restrict__ weight,
    BitsT* __restrict__ out,
    int64_t tokens,
    int64_t hidden,
    int64_t org_start,
    int64_t org_end,
    int64_t added_start,
    int64_t added_end,
    int64_t added_base,
    int64_t w_off, int64_t w_s0, int64_t w_s1) {
    const int64_t total = tokens * hidden;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t tok = idx / hidden;
        const int64_t col = idx % hidden;
        const int64_t token_id = static_cast<int64_t>(ids[tok]);
        const bool in_org = (token_id >= org_start) && (token_id < org_end);
        const bool in_added = (token_id >= added_start) && (token_id < added_end);
        if (in_org) {
            const int64_t row = token_id - org_start;
            out[idx] = weight[w_off + row * w_s0 + col * w_s1];
        } else if (in_added) {
            const int64_t row = (token_id - added_start) + added_base;
            out[idx] = weight[w_off + row * w_s0 + col * w_s1];
        } else {
            out[idx] = BitsT(0);
        }
    }
}

template <typename T>
__global__ void per_token_group_quant_int8_kernel(
    const T* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int64_t rows,
    int64_t num_groups,
    int64_t group_size,
    float eps,
    int64_t x_off, int64_t x_s0, int64_t x_s1) {
    const int64_t total_groups = rows * num_groups;
    const int tid = threadIdx.x;
    __shared__ float s_max[256];
    for (int64_t gidx = static_cast<int64_t>(blockIdx.x); gidx < total_groups; gidx += gridDim.x) {
        const int64_t r = gidx / num_groups;
        const int64_t g = gidx % num_groups;
        const int64_t col_base = g * group_size;
        const int64_t x_row_base = x_off + r * x_s0;
        float lmax = 0.0f;
        for (int64_t c = tid; c < group_size; c += blockDim.x) {
            float v = fabsf(static_cast<float>(x[x_row_base + (col_base + c) * x_s1]));
            if (isnan(v) || v > lmax) lmax = v;
        }
        s_max[tid] = lmax;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float a = s_max[tid], b = s_max[tid + stride];
                s_max[tid] = (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
            }
            __syncthreads();
        }
        const float gmax = s_max[0];
        const float scale = isnan(gmax) ? NAN : (fmaxf(gmax, eps) / 127.0f);
        if (tid == 0) s_out[gidx] = scale;
        const int64_t q_base = gidx * group_size;
        for (int64_t c = tid; c < group_size; c += blockDim.x) {
            if (isnan(scale)) {
                q_out[q_base + c] = 0;
            } else {
                float v = static_cast<float>(x[x_row_base + (col_base + c) * x_s1]) / scale;
                if (isnan(v)) {
                    q_out[q_base + c] = 0;
                } else {
                    v = fminf(fmaxf(v, -128.0f), 127.0f);
                    q_out[q_base + c] = static_cast<int8_t>(rintf(v));
                }
            }
        }
        __syncthreads();
    }
}

template <typename T, bool TANH_APPROX>
__global__ void gelu_and_mul_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t rows,
    int64_t d) {
    const int64_t total = rows * d;
    const int64_t stride = 2 * d;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t r = idx / d;
        const int64_t c = idx % d;
        const float g = static_cast<float>(x[r * stride + c]);
        const float u = static_cast<float>(x[r * stride + d + c]);
        float act;
        if (isnan(g)) {
            act = g;
        } else if (isinf(g)) {
            act = (g < 0.0f) ? 0.0f : g;
        } else if (TANH_APPROX) {
            const float kAlpha = 0.7978845608028654f;  // sqrt(2 / pi)
            const float inner = kAlpha * (g + 0.044715f * g * g * g);
            act = 0.5f * g * (1.0f + tanhf(inner));
        } else {
            const float kInvSqrt2 = 0.7071067811865475f;
            act = (g < 0.0f)
                ? (0.5f * g * erfcf(-g * kInvSqrt2))
                : (0.5f * g * (1.0f + erff(g * kInvSqrt2)));
        }
        out[idx] = T(act * u);
    }
}

template <typename LogitT, typename MaskT, typename PenT>
__global__ void apply_repetition_penalty_kernel(
    const LogitT* __restrict__ logits,
    const MaskT* __restrict__ seen,
    const PenT* __restrict__ penalties,
    LogitT* __restrict__ out,
    int64_t rows,
    int64_t vocab,
    int64_t l_off, int64_t l_s0, int64_t l_s1,
    int64_t m_off, int64_t m_s0, int64_t m_s1) {
    const int64_t total = rows * vocab;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t r = idx / vocab;
        const int64_t c = idx % vocab;
        const float val = static_cast<float>(logits[l_off + r * l_s0 + c * l_s1]);
        const bool is_seen = (static_cast<int64_t>(seen[m_off + r * m_s0 + c * m_s1]) != 0);
        if (is_seen) {
            const float p = static_cast<float>(penalties[r]);
            out[idx] = LogitT((val > 0.0f) ? (val / p) : (val * p));
        } else {
            out[idx] = LogitT(val);
        }
    }
}

}  // namespace jt_serving_sel
"""


@lru_cache(maxsize=32)
def _ragged_topk_src(use_lengths, two_d, relative, check_bounds):
    end_t = "int32_t" if use_lengths else "in2_type"
    end_p = "nullptr" if use_lengths else "in2_p"
    return (
        r"""
        const int64_t rows = static_cast<int64_t>(data["rows"]);
        const int64_t cols = static_cast<int64_t>(data["cols"]);
        const int32_t k = static_cast<int32_t>(data["k"]);
        const int32_t sort_n = static_cast<int32_t>(data["sort_n"]);
        const int32_t next_n = static_cast<int32_t>(data["next_n"]);
        const int32_t pad_value = static_cast<int32_t>(data["pad_value"]);
        const int64_t sc_off = static_cast<int64_t>(data["sc_off"]);
        const int64_t sc_s0 = static_cast<int64_t>(data["sc_s0"]);
        const int64_t sc_s1 = static_cast<int64_t>(data["sc_s1"]);
        CHECK(cudaMemsetAsync(out2_p, 0, sizeof(int32_t)) == cudaSuccess);
        const int blocks = (rows > 65535) ? 65535 : static_cast<int>(rows);
        if (blocks > 0) {
            jt_serving_sel::ragged_topk_kernel<
                in1_type, __ET__, out1_type, __UL__, __TD__, __RL__, __CB__>
                <<<blocks, 256>>>(
                    in0_p, in1_p, __EP__, out0_p, out1_p, out2_p,
                    rows, cols, k, sort_n, next_n, pad_value,
                    sc_off, sc_s0, sc_s1);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__ET__", end_t)
        .replace("__EP__", end_p)
        .replace("__UL__", "true" if use_lengths else "false")
        .replace("__TD__", "true" if two_d else "false")
        .replace("__RL__", "true" if relative else "false")
        .replace("__CB__", "true" if check_bounds else "false")
    )


@optional_kernel(
    "nn.ragged_topk_indices.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_DTYPES,
)
def _ragged_topk_indices_cuda(
    scores,
    k,
    *,
    lengths=None,
    starts=None,
    ends=None,
    next_n=1,
    pad_value=-1,
    relative_indices=True,
    check_bounds=False,
):
    use_lengths = lengths is not None
    tensors = [scores, lengths] if use_lengths else [scores, starts, ends]
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    scores = scores.detach()

    rows, cols = int(scores.shape[0]), int(scores.shape[1])
    if rows <= 0 or k <= 0:
        return None
    sort_n = _next_pow2(k)
    if rows * sort_n > (1 << 27):
        return None

    sc_root, sc_st, sc_off = _resolve_input_layout(scores)
    if use_lengths:
        two_d = (lengths.ndim == 2)
        inputs = [sc_root, lengths.detach().reshape((-1,)).contiguous()]
    else:
        two_d = False
        inputs = [sc_root, starts.detach().contiguous(), ends.detach().contiguous()]

    data = {
        "rows": rows,
        "cols": cols,
        "k": k,
        "sort_n": sort_n,
        "next_n": next_n,
        "pad_value": pad_value,
        "sc_off": sc_off,
        "sc_s0": sc_st[0],
        "sc_s1": sc_st[1],
    }
    indices, _, err_flag = jt.code(
        [(rows, k), (rows, sort_n), (1,)],
        ["int32", "uint64", "int32"],
        inputs,
        cuda_header=_SERVING_SELECTION_HEADER,
        cuda_src=_ragged_topk_src(use_lengths, two_d, relative_indices, check_bounds),
        data=data,
    )
    if check_bounds:
        err = int(err_flag.numpy()[0])
        if err & 1:
            raise ValueError("ragged_topk_indices invalid interval bounds for cols=%d" % cols)
        if err & 2:
            raise ValueError("ragged_topk_indices requires finite scores in active interval")
    return _stop_grad_outputs(indices)


@lru_cache(maxsize=4)
def _vocab_emb_src(bits):
    bits_t = "uint32_t" if bits == 32 else "uint16_t"
    return (
        r"""
        const int64_t tokens = static_cast<int64_t>(data["tokens"]);
        const int64_t hidden = static_cast<int64_t>(data["hidden"]);
        const int64_t org_start = static_cast<int64_t>(data["org_start"]);
        const int64_t org_end = static_cast<int64_t>(data["org_end"]);
        const int64_t added_start = static_cast<int64_t>(data["added_start"]);
        const int64_t added_end = static_cast<int64_t>(data["added_end"]);
        const int64_t added_base = static_cast<int64_t>(data["added_base"]);
        const int64_t w_off = static_cast<int64_t>(data["w_off"]);
        const int64_t w_s0 = static_cast<int64_t>(data["w_s0"]);
        const int64_t w_s1 = static_cast<int64_t>(data["w_s1"]);
        const int64_t total = tokens * hidden;
        if (total > 0) {
            const int64_t raw_b = (total + 255) / 256;
            const int blocks = (raw_b > 65535) ? 65535 : static_cast<int>(raw_b);
            jt_serving_sel::vocab_parallel_embedding_kernel<in0_type, __BT__><<<blocks, 256>>>(
                in0_p,
                reinterpret_cast<const __BT__*>(in1_p),
                reinterpret_cast<__BT__*>(out0_p),
                tokens, hidden, org_start, org_end, added_start, added_end, added_base,
                w_off, w_s0, w_s1);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__BT__", bits_t)
    )


@optional_kernel(
    "nn.vocab_parallel_embedding.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_DTYPES,
)
def _vocab_parallel_embedding_cuda(
    ids,
    weight,
    *,
    org_start,
    org_end,
    padding,
    added_start,
    added_end,
):
    tensors = (ids, weight)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    tokens = int(ids.shape[0])
    hidden = int(weight.shape[1])
    if tokens <= 0 or hidden <= 0 or int(weight.shape[0]) <= 0:
        return None
    added_base = (org_end - org_start) + padding
    if max(org_start, org_end, added_start, added_end, added_base) > (1 << 53):
        return None

    w_root, w_st, w_off = _resolve_input_layout(weight)
    dt = _jittor_dtype_name(weight.dtype)
    bits = 32 if dt == "float32" else 16
    data = {
        "tokens": tokens,
        "hidden": hidden,
        "org_start": org_start,
        "org_end": org_end,
        "added_start": added_start,
        "added_end": added_end,
        "added_base": added_base,
        "w_off": w_off,
        "w_s0": w_st[0],
        "w_s1": w_st[1],
    }
    out = jt.code(
        (tokens, hidden),
        dt,
        [ids.detach().contiguous(), w_root],
        cuda_header=_SERVING_SELECTION_HEADER,
        cuda_src=_vocab_emb_src(bits),
        data=data,
    )
    return _stop_grad_outputs(out)


@lru_cache(maxsize=2)
def _int8_quant_src():
    return r"""
        const int64_t rows = static_cast<int64_t>(data["rows"]);
        const int64_t num_groups = static_cast<int64_t>(data["num_groups"]);
        const int64_t group_size = static_cast<int64_t>(data["group_size"]);
        const float eps = static_cast<float>(data["eps"]);
        const int64_t x_off = static_cast<int64_t>(data["x_off"]);
        const int64_t x_s0 = static_cast<int64_t>(data["x_s0"]);
        const int64_t x_s1 = static_cast<int64_t>(data["x_s1"]);
        const int64_t total_g = rows * num_groups;
        const int blocks = (total_g > 65535) ? 65535 : static_cast<int>(total_g);
        if (blocks > 0) {
            jt_serving_sel::per_token_group_quant_int8_kernel<in0_type><<<blocks, 256>>>(
                in0_p, out0_p, out1_p, rows, num_groups, group_size, eps,
                x_off, x_s0, x_s1);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
    """


@optional_kernel(
    "nn.per_token_group_quant_int8.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_DTYPES,
)
def _per_token_group_quant_int8_cuda(x, group_size, *, eps=1e-10):
    if not isinstance(x, jt.Var):
        return None
    if not _same_cuda_device((x,)):
        return None
    x = x.detach()
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    if rows <= 0 or hidden <= 0:
        return None
    num_groups = hidden // group_size
    x_root, x_st, x_off = _resolve_input_layout(x)
    data = {
        "rows": rows,
        "num_groups": num_groups,
        "group_size": group_size,
        "eps": float(eps),
        "x_off": x_off,
        "x_s0": x_st[0],
        "x_s1": x_st[1],
    }
    q, s = jt.code(
        [(rows, hidden), (rows, num_groups)],
        ["int8", "float32"],
        [x_root],
        cuda_header=_SERVING_SELECTION_HEADER,
        cuda_src=_int8_quant_src(),
        data=data,
    )
    return _stop_grad_outputs((q, s))


@lru_cache(maxsize=4)
def _gelu_and_mul_src(tanh_approx):
    return (
        r"""
        const int64_t rows = static_cast<int64_t>(data["rows"]);
        const int64_t d = static_cast<int64_t>(data["d"]);
        const int64_t total = rows * d;
        if (total > 0) {
            const int64_t raw_b = (total + 255) / 256;
            const int blocks = (raw_b > 65535) ? 65535 : static_cast<int>(raw_b);
            jt_serving_sel::gelu_and_mul_kernel<in0_type, __TA__><<<blocks, 256>>>(
                in0_p, out0_p, rows, d);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__TA__", "true" if tanh_approx else "false")
    )


@optional_kernel(
    "nn.packed_gelu_and_mul.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_DTYPES,
)
def _gelu_and_mul_cuda(x, approximate="none"):
    if not isinstance(x, jt.Var):
        return None
    if _output_requires_grad((x,)):
        return None
    if not _same_cuda_device((x,)):
        return None
    last = int(x.shape[-1])
    d = last // 2
    if d <= 0:
        return None
    out_shape = tuple(int(s) for s in x.shape[:-1]) + (d,)
    rows = 1
    for s in x.shape[:-1]:
        rows *= int(s)
    if rows <= 0:
        return None
    x_c = x.detach().contiguous().reshape((rows, last))
    dt = _jittor_dtype_name(x.dtype)
    out = jt.code(
        out_shape,
        dt,
        [x_c],
        cuda_header=_SERVING_SELECTION_HEADER,
        cuda_src=_gelu_and_mul_src(approximate == "tanh"),
        data={"rows": rows, "d": d},
    )
    return _stop_grad_outputs(out)


@lru_cache(maxsize=2)
def _rep_penalty_src():
    return r"""
        const int64_t rows = static_cast<int64_t>(data["rows"]);
        const int64_t vocab = static_cast<int64_t>(data["vocab"]);
        const int64_t l_off = static_cast<int64_t>(data["l_off"]);
        const int64_t l_s0 = static_cast<int64_t>(data["l_s0"]);
        const int64_t l_s1 = static_cast<int64_t>(data["l_s1"]);
        const int64_t m_off = static_cast<int64_t>(data["m_off"]);
        const int64_t m_s0 = static_cast<int64_t>(data["m_s0"]);
        const int64_t m_s1 = static_cast<int64_t>(data["m_s1"]);
        const int64_t total = rows * vocab;
        if (total > 0) {
            const int64_t raw_b = (total + 255) / 256;
            const int blocks = (raw_b > 65535) ? 65535 : static_cast<int>(raw_b);
            jt_serving_sel::apply_repetition_penalty_kernel<in0_type, in1_type, in2_type><<<blocks, 256>>>(
                in0_p, in1_p, in2_p, out0_p, rows, vocab,
                l_off, l_s0, l_s1, m_off, m_s0, m_s1);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
    """


@optional_kernel(
    "nn.apply_repetition_penalty.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_DTYPES,
)
def _apply_repetition_penalty_cuda(logits, seen_mask, penalties):
    tensors = (logits, seen_mask, penalties)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if rows <= 0 or vocab <= 0:
        return None
    l_root, l_st, l_off = _resolve_input_layout(logits)
    m_root, m_st, m_off = _resolve_input_layout(seen_mask)
    dt = _jittor_dtype_name(logits.dtype)
    data = {
        "rows": rows,
        "vocab": vocab,
        "l_off": l_off,
        "l_s0": l_st[0],
        "l_s1": l_st[1],
        "m_off": m_off,
        "m_s0": m_st[0],
        "m_s1": m_st[1],
    }
    out = jt.code(
        (rows, vocab),
        dt,
        [l_root, m_root, penalties.detach().contiguous()],
        cuda_header=_SERVING_SELECTION_HEADER,
        cuda_src=_rep_penalty_src(),
        data=data,
    )
    return _stop_grad_outputs(out)
