"""Private CUDA inference kernels for MoE routing, grouped alignment, and permutation."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from .fused_attention_f32_cuda import _view_root

_ALL_SUPPORTED_DTYPES = {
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
    """Return ``(backing_var, strides, offset)`` for any non-negative strided view."""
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


_MOE_ROUTING_HEADER = r"""
#include <math.h>
#include <stdint.h>

namespace jt_moe_routing {

__device__ __forceinline__ bool is_better_score(float cand_v, int32_t cand_i, float best_v, int32_t best_i) {
    if (cand_i < 0) return false;
    if (best_i < 0) return true;
    const bool cand_nan = isnan(cand_v);
    const bool best_nan = isnan(best_v);
    if (cand_nan && best_nan) return cand_i < best_i;
    if (cand_nan) return false;
    if (best_nan) return true;
    if (cand_v > best_v) return true;
    if (cand_v == best_v) return cand_i < best_i;
    return false;
}

__device__ __forceinline__ float canon_zero(float v) {
    return (v == 0.0f) ? 0.0f : v;
}

template <int SCORING>
__device__ __forceinline__ float eval_pointwise_score(float x) {
    float v = x;
    if (SCORING == 1) {
        if (x >= 0.0f) {
            v = 1.0f / (1.0f + expf(-x));
        } else {
            float ex = expf(x);
            v = ex / (1.0f + ex);
        }
    } else if (SCORING == 2) {
        if (x < -30.0f) {
            v = expf(0.5f * x);
        } else if (x > 20.0f) {
            v = sqrtf(x);
        } else {
            v = sqrtf(log1pf(expf(x)));
        }
    }
    return isfinite(v) ? v : 0.0f;
}

// One block (256 threads) per token row; supports arbitrary experts and k <= 32.
// SCORING: 0 = softmax, 1 = sigmoid, 2 = sqrt_softplus.
template <typename LogitT, typename BiasT, typename MaskT, typename IdxT,
          int SCORING, bool HAS_BIAS, bool HAS_MASK, bool RENORM, bool RET_SRC>
__global__ void moe_topk_kernel(
    const LogitT* __restrict__ logits,
    const BiasT* __restrict__ bias,
    const MaskT* __restrict__ pad_mask,
    float* __restrict__ out_weights,
    IdxT* __restrict__ out_indices,
    int32_t* __restrict__ out_sources,
    int64_t rows,
    int64_t experts,
    int32_t k,
    double scaling_factor,
    int64_t log_off, int64_t log_s0, int64_t log_s1) {
    const int tid = threadIdx.x;
    __shared__ float s_val[256];
    __shared__ double s_dsum[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t s_picked[32];
    __shared__ float s_chosen_w[32];
    __shared__ float s_row_max;
    __shared__ double s_row_sum;
    __shared__ int s_padded;

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows; row += gridDim.x) {
        const int64_t row_base = log_off + row * log_s0;
        if (tid == 0) {
            s_padded = (HAS_MASK && static_cast<int64_t>(pad_mask[row]) != 0) ? 1 : 0;
            s_row_max = 0.0f;
            s_row_sum = 1.0;
        }
        __syncthreads();
        const bool padded = (s_padded != 0);

        if (SCORING == 0) {
            float lmax = -INFINITY;
            for (int64_t e = tid; e < experts; e += blockDim.x) {
                float x = static_cast<float>(logits[row_base + e * log_s1]);
                if (isnan(x) || x > lmax) lmax = x;
            }
            s_val[tid] = lmax;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float a = s_val[tid], b = s_val[tid + stride];
                    s_val[tid] = (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
                }
                __syncthreads();
            }
            if (tid == 0) s_row_max = s_val[0];
            __syncthreads();

            const float rmax = s_row_max;
            double lsum = 0.0;
            for (int64_t e = tid; e < experts; e += blockDim.x) {
                float x = static_cast<float>(logits[row_base + e * log_s1]);
                lsum += static_cast<double>(expf(x - rmax));
            }
            s_dsum[tid] = lsum;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) s_dsum[tid] += s_dsum[tid + stride];
                __syncthreads();
            }
            if (tid == 0) s_row_sum = s_dsum[0];
            __syncthreads();
        }

        const float rmax = s_row_max;
        const double rsum = s_row_sum;

        for (int32_t rank = 0; rank < k; ++rank) {
            float best_v = -INFINITY;
            int32_t best_i = -1;

            for (int64_t e = tid; e < experts; e += blockDim.x) {
                bool already = false;
                for (int32_t prev = 0; prev < rank; ++prev) {
                    if (s_picked[prev] == static_cast<int32_t>(e)) {
                        already = true;
                        break;
                    }
                }
                if (already) continue;

                float sc = 0.0f;
                float ch = 0.0f;
                if (SCORING == 2 && padded) {
                    sc = 0.0f;
                    ch = 0.0f;
                } else {
                    float x = static_cast<float>(logits[row_base + e * log_s1]);
                    if (SCORING == 0) {
                        float tmp = static_cast<float>(static_cast<double>(expf(x - rmax)) / rsum);
                        sc = isfinite(tmp) ? tmp : 0.0f;
                    } else {
                        sc = eval_pointwise_score<SCORING>(x);
                    }
                    ch = HAS_BIAS ? (sc + static_cast<float>(bias[e])) : sc;
                }

                if (is_better_score(ch, static_cast<int32_t>(e), best_v, best_i)) {
                    best_v = ch;
                    best_i = static_cast<int32_t>(e);
                }
            }

            s_val[tid] = best_v;
            s_idx[tid] = best_i;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    if (is_better_score(s_val[tid + stride], s_idx[tid + stride], s_val[tid], s_idx[tid])) {
                        s_val[tid] = s_val[tid + stride];
                        s_idx[tid] = s_idx[tid + stride];
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                const int32_t win = s_idx[0];
                s_picked[rank] = win;
                if (SCORING == 2 && padded) {
                    s_chosen_w[rank] = 0.0f;
                } else {
                    float x = static_cast<float>(logits[row_base + static_cast<int64_t>(win) * log_s1]);
                    if (SCORING == 0) {
                        float tmp = static_cast<float>(static_cast<double>(expf(x - rmax)) / rsum);
                        s_chosen_w[rank] = isfinite(tmp) ? tmp : 0.0f;
                    } else {
                        s_chosen_w[rank] = eval_pointwise_score<SCORING>(x);
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            double total = 0.0;
            for (int32_t rank = 0; rank < k; ++rank) total += static_cast<double>(s_chosen_w[rank]);
            const bool use_norm = RENORM && (total > 0.0);
            const double scale_d = scaling_factor;
            const int64_t out_base = row * k;
            for (int32_t rank = 0; rank < k; ++rank) {
                const double v = static_cast<double>(s_chosen_w[rank]);
                const double res = use_norm ? ((v / total) * scale_d) : (v * scale_d);
                out_weights[out_base + rank] = static_cast<float>(res);
                out_indices[out_base + rank] = padded ? static_cast<IdxT>(-1) : static_cast<IdxT>(s_picked[rank]);
                if (RET_SRC) {
                    out_sources[out_base + rank] = static_cast<int32_t>(static_cast<int64_t>(rank) * rows + row);
                }
            }
        }
        __syncthreads();
    }
}

// One block (256 threads) per token row; supports num_groups <= 256, k <= 32.
// SCORING: 0 = probability, 1 = sigmoid (0.5 * tanh(0.5 * x) + 0.5).
template <typename ScoreT, typename BiasT, int SCORING, bool HAS_BIAS, bool RENORM>
__global__ void moe_grouped_topk_kernel(
    const ScoreT* __restrict__ scores,
    const BiasT* __restrict__ bias,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    int64_t rows,
    int64_t experts,
    int32_t num_groups,
    int32_t topk_groups,
    int32_t k,
    double scaling_factor,
    int64_t sc_off, int64_t sc_s0, int64_t sc_s1) {
    const int tid = threadIdx.x;
    const int64_t group_size = experts / num_groups;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ float s_group_scores[256];
    __shared__ uint8_t s_group_allowed[256];
    __shared__ int32_t s_picked[32];
    __shared__ float s_chosen_w[32];

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows; row += gridDim.x) {
        const int64_t row_base = sc_off + row * sc_s0;

        if (num_groups > 1 && topk_groups < num_groups) {
            for (int32_t g = tid; g < num_groups; g += blockDim.x) {
                const int64_t gbase = static_cast<int64_t>(g) * group_size;
                float first_v = -INFINITY;
                float second_v = -INFINITY;
                for (int64_t off = 0; off < group_size; ++off) {
                    const int64_t e = gbase + off;
                    float sc = static_cast<float>(scores[row_base + e * sc_s1]);
                    if (SCORING == 1) sc = 0.5f * tanhf(0.5f * sc) + 0.5f;
                    float ch = HAS_BIAS ? (sc + static_cast<float>(bias[e])) : sc;
                    ch = canon_zero(ch);
                    if (group_size == 1) {
                        first_v = ch;
                    } else if (ch > first_v) {
                        second_v = first_v;
                        first_v = ch;
                    } else if (ch > second_v) {
                        second_v = ch;
                    }
                }
                s_group_scores[g] = (group_size == 1) ? first_v : (first_v + second_v);
                s_group_allowed[g] = 0;
            }
            __syncthreads();

            if (tid == 0) {
                for (int32_t tg = 0; tg < topk_groups; ++tg) {
                    float best_gv = -INFINITY;
                    int32_t best_g = -1;
                    for (int32_t g = 0; g < num_groups; ++g) {
                        if (s_group_allowed[g]) continue;
                        if (is_better_score(s_group_scores[g], g, best_gv, best_g)) {
                            best_gv = s_group_scores[g];
                            best_g = g;
                        }
                    }
                    if (best_g >= 0) s_group_allowed[best_g] = 1;
                }
            }
            __syncthreads();
        } else {
            for (int32_t g = tid; g < num_groups; g += blockDim.x) s_group_allowed[g] = 1;
            __syncthreads();
        }

        for (int32_t rank = 0; rank < k; ++rank) {
            float best_v = -INFINITY;
            int32_t best_i = -1;
            for (int64_t e = tid; e < experts; e += blockDim.x) {
                const int32_t g = static_cast<int32_t>(e / group_size);
                if (!s_group_allowed[g]) continue;
                bool already = false;
                for (int32_t prev = 0; prev < rank; ++prev) {
                    if (s_picked[prev] == static_cast<int32_t>(e)) {
                        already = true;
                        break;
                    }
                }
                if (already) continue;
                float sc = static_cast<float>(scores[row_base + e * sc_s1]);
                if (SCORING == 1) sc = 0.5f * tanhf(0.5f * sc) + 0.5f;
                float ch = HAS_BIAS ? (sc + static_cast<float>(bias[e])) : sc;
                ch = canon_zero(ch);
                if (is_better_score(ch, static_cast<int32_t>(e), best_v, best_i)) {
                    best_v = ch;
                    best_i = static_cast<int32_t>(e);
                }
            }
            s_val[tid] = best_v;
            s_idx[tid] = best_i;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    if (is_better_score(s_val[tid + stride], s_idx[tid + stride], s_val[tid], s_idx[tid])) {
                        s_val[tid] = s_val[tid + stride];
                        s_idx[tid] = s_idx[tid + stride];
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                const int32_t win = s_idx[0];
                s_picked[rank] = win;
                float sc = static_cast<float>(scores[row_base + static_cast<int64_t>(win) * sc_s1]);
                if (SCORING == 1) sc = 0.5f * tanhf(0.5f * sc) + 0.5f;
                s_chosen_w[rank] = sc;
            }
            __syncthreads();
        }

        if (tid == 0) {
            double total = 0.0;
            for (int32_t rank = 0; rank < k; ++rank) total += static_cast<double>(s_chosen_w[rank]);
            const double denom = total + 1e-20;
            const double scale_d = scaling_factor;
            const int64_t out_base = row * k;
            for (int32_t rank = 0; rank < k; ++rank) {
                const double v = static_cast<double>(s_chosen_w[rank]);
                const double res = RENORM ? ((v / denom) * scale_d) : (v * scale_d);
                out_weights[out_base + rank] = static_cast<float>(res);
                out_indices[out_base + rank] = s_picked[rank];
            }
        }
        __syncthreads();
    }
}

// SCORING: 0 = identity, 1 = sigmoid, 2 = sqrt_softplus.
template <typename LogitT, typename TidT, typename TableT, typename MaskT,
          int SCORING, bool HAS_MASK, bool RENORM>
__global__ void moe_hash_route_kernel(
    const LogitT* __restrict__ logits,
    const TidT* __restrict__ token_ids,
    const TableT* __restrict__ expert_table,
    const MaskT* __restrict__ pad_mask,
    float* __restrict__ out_weights,
    TableT* __restrict__ out_indices,
    int64_t rows,
    int64_t experts,
    int64_t vocab,
    int64_t k,
    double scaling_factor,
    int64_t log_off, int64_t log_s0, int64_t log_s1) {
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < rows;
         row += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t out_base = row * k;
        const bool padded = HAS_MASK && (static_cast<int64_t>(pad_mask[row]) != 0);
        if (padded) {
            for (int64_t j = 0; j < k; ++j) {
                out_weights[out_base + j] = 0.0f;
                out_indices[out_base + j] = static_cast<TableT>(-1);
            }
            continue;
        }
        const int64_t tid = static_cast<int64_t>(token_ids[row]);
        if (tid < 0 || tid >= vocab) {
            for (int64_t j = 0; j < k; ++j) {
                out_weights[out_base + j] = 0.0f;
                out_indices[out_base + j] = static_cast<TableT>(-1);
            }
            continue;
        }
        const int64_t row_base = log_off + row * log_s0;
        const int64_t tbl_base = tid * k;
        double total = 0.0;
        for (int64_t j = 0; j < k; ++j) {
            const int64_t e = static_cast<int64_t>(expert_table[tbl_base + j]);
            if (e < 0 || e >= experts) {
                out_weights[out_base + j] = 0.0f;
                out_indices[out_base + j] = static_cast<TableT>(-1);
            } else {
                float x = static_cast<float>(logits[row_base + e * log_s1]);
                float v = (SCORING == 0) ? (isfinite(x) ? x : 0.0f) : eval_pointwise_score<SCORING>(x);
                out_weights[out_base + j] = v;
                out_indices[out_base + j] = static_cast<TableT>(e);
                total += static_cast<double>(v);
            }
        }
        const bool use_norm = RENORM && (total > 0.0);
        const double scale_d = scaling_factor;
        for (int64_t j = 0; j < k; ++j) {
            if (static_cast<int64_t>(out_indices[out_base + j]) < 0) {
                out_weights[out_base + j] = 0.0f;
            } else {
                const double v = static_cast<double>(out_weights[out_base + j]);
                const double res = use_norm ? ((v / total) * scale_d) : (v * scale_d);
                out_weights[out_base + j] = static_cast<float>(res);
            }
        }
    }
}

template <typename CountT, typename OffT>
__global__ void moe_batched_align_prefix_kernel(
    const CountT* __restrict__ counts,
    OffT* __restrict__ offsets,
    int32_t* __restrict__ total_post_pad,
    int64_t num_experts,
    int64_t max_tokens,
    int64_t block_size) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int64_t acc = 0;
    for (int64_t e = 0; e < num_experts; ++e) {
        offsets[e] = static_cast<OffT>(acc);
        int64_t n = static_cast<int64_t>(counts[e]);
        if (n < 0) n = 0;
        if (n > max_tokens) n = max_tokens;
        acc += ((n + block_size - 1) / block_size) * block_size;
    }
    total_post_pad[0] = static_cast<int32_t>(acc);
}

__global__ void moe_batched_align_init_kernel(
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t sentinel,
    int64_t capacity,
    int64_t num_blocks) {
    const int64_t limit = (capacity > num_blocks) ? capacity : num_blocks;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < limit;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (i < capacity) sorted_ids[i] = sentinel;
        if (i < num_blocks) expert_ids[i] = -1;
    }
}

template <typename CountT, typename OffT>
__global__ void moe_batched_align_populate_kernel(
    const CountT* __restrict__ counts,
    const OffT* __restrict__ offsets,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int64_t num_experts,
    int64_t max_tokens,
    int64_t block_size) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x); e < num_experts; e += gridDim.x) {
        int64_t n = static_cast<int64_t>(counts[e]);
        if (n < 0) n = 0;
        if (n > max_tokens) n = max_tokens;
        if (n == 0) continue;
        const int64_t base = static_cast<int64_t>(offsets[e]);
        const int64_t n_blocks = (n + block_size - 1) / block_size;
        const int64_t b_base = base / block_size;
        const int64_t tok_base = e * max_tokens;
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            sorted_ids[base + i] = static_cast<int32_t>(tok_base + i);
        }
        for (int64_t b = threadIdx.x; b < n_blocks; b += blockDim.x) {
            expert_ids[b_base + b] = static_cast<int32_t>(e);
        }
    }
}

template <typename EnT, typename ActT, bool HAS_EN, bool HAS_ACT>
__device__ __forceinline__ bool group_is_active(
    const EnT* __restrict__ enabled,
    const ActT* __restrict__ active,
    int64_t g,
    int64_t active_len) {
    if (HAS_EN && static_cast<int64_t>(enabled[g]) == 0) return false;
    if (HAS_ACT) {
        bool found = false;
        for (int64_t i = 0; i < active_len; ++i) {
            if (static_cast<int64_t>(active[i]) == g) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

template <typename RouteT, typename MapT, bool HAS_MAP>
__device__ __forceinline__ int64_t resolve_expert_id(
    const RouteT* __restrict__ routes,
    const MapT* __restrict__ expert_map,
    int64_t idx,
    int64_t num_experts) {
    int64_t e = static_cast<int64_t>(routes[idx]);
    if (e < 0 || e >= num_experts) return -1;
    if (HAS_MAP) {
        e = static_cast<int64_t>(expert_map[e]);
        if (e < 0 || e >= num_experts) return -1;
    }
    return e;
}

template <typename RouteT, typename GroupT, typename EnT, typename ActT, typename MapT, typename OffT,
          bool HAS_EN, bool HAS_ACT, bool HAS_MAP>
__global__ void moe_grouped_align_count_kernel(
    const RouteT* __restrict__ routes,
    const GroupT* __restrict__ group_ids,
    const EnT* __restrict__ enabled,
    const ActT* __restrict__ active,
    const MapT* __restrict__ expert_map,
    OffT* __restrict__ offsets,
    int64_t n,
    int64_t topk,
    int64_t num_experts,
    int64_t block_size,
    int64_t num_groups,
    int64_t active_len) {
    const int64_t total_pairs = num_groups * num_experts;
    __shared__ int64_t s_sum[256];
    for (int64_t pair = static_cast<int64_t>(blockIdx.x); pair < total_pairs; pair += gridDim.x) {
        const int64_t g = pair / num_experts;
        const int64_t e = pair % num_experts;
        const bool is_act = group_is_active<EnT, ActT, HAS_EN, HAS_ACT>(enabled, active, g, active_len);
        int64_t local = 0;
        if (is_act) {
            for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
                if (static_cast<int64_t>(group_ids[i / topk]) == g) {
                    if (resolve_expert_id<RouteT, MapT, HAS_MAP>(routes, expert_map, i, num_experts) == e) {
                        ++local;
                    }
                }
            }
        }
        s_sum[threadIdx.x] = local;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const int64_t cnt = s_sum[0];
            offsets[pair] = static_cast<OffT>(((cnt + block_size - 1) / block_size) * block_size);
        }
        __syncthreads();
    }
}

template <typename OffT>
__global__ void moe_grouped_align_prefix_kernel(
    OffT* __restrict__ offsets,
    int32_t* __restrict__ totals,
    int64_t num_groups,
    int64_t num_experts) {
    for (int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < num_groups;
         g += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        int64_t acc = 0;
        const int64_t base = g * num_experts;
        for (int64_t e = 0; e < num_experts; ++e) {
            const int64_t v = static_cast<int64_t>(offsets[base + e]);
            offsets[base + e] = static_cast<OffT>(acc);
            acc += v;
        }
        totals[g] = static_cast<int32_t>(acc);
    }
}

__global__ void moe_grouped_align_init_kernel(
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t n_sentinel,
    int64_t total_sorted,
    int64_t total_blocks) {
    const int64_t limit = (total_sorted > total_blocks) ? total_sorted : total_blocks;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < limit;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (i < total_sorted) sorted_ids[i] = n_sentinel;
        if (i < total_blocks) expert_ids[i] = -1;
    }
}

template <typename RouteT, typename GroupT, typename EnT, typename ActT, typename MapT, typename OffT,
          bool HAS_EN, bool HAS_ACT, bool HAS_MAP>
__global__ void moe_grouped_align_populate_kernel(
    const RouteT* __restrict__ routes,
    const GroupT* __restrict__ group_ids,
    const EnT* __restrict__ enabled,
    const ActT* __restrict__ active,
    const MapT* __restrict__ expert_map,
    const OffT* __restrict__ offsets,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int64_t n,
    int64_t topk,
    int64_t num_experts,
    int64_t block_size,
    int64_t num_groups,
    int64_t cap_per_group,
    int64_t blocks_per_group,
    int64_t active_len) {
    const int64_t total_pairs = num_groups * num_experts;
    __shared__ int64_t s_scan[256];
    for (int64_t pair = static_cast<int64_t>(blockIdx.x); pair < total_pairs; pair += gridDim.x) {
        const int64_t g = pair / num_experts;
        const int64_t e = pair % num_experts;
        if (!group_is_active<EnT, ActT, HAS_EN, HAS_ACT>(enabled, active, g, active_len)) continue;
        const int64_t base = static_cast<int64_t>(offsets[pair]);
        const int64_t g_sort_base = g * cap_per_group;
        const int64_t g_blk_base = g * blocks_per_group;
        int64_t written = 0;
        for (int64_t start = 0; start < n; start += blockDim.x) {
            const int64_t idx = start + threadIdx.x;
            int64_t hit = 0;
            if (idx < n && static_cast<int64_t>(group_ids[idx / topk]) == g) {
                if (resolve_expert_id<RouteT, MapT, HAS_MAP>(routes, expert_map, idx, num_experts) == e) {
                    hit = 1;
                }
            }
            s_scan[threadIdx.x] = hit;
            __syncthreads();
            for (int stride = 1; stride < 256; stride <<= 1) {
                int64_t add = (threadIdx.x >= stride) ? s_scan[threadIdx.x - stride] : 0;
                __syncthreads();
                s_scan[threadIdx.x] += add;
                __syncthreads();
            }
            if (hit) {
                const int64_t rank = written + s_scan[threadIdx.x] - 1;
                const int64_t dest = base + rank;
                if (dest < cap_per_group) {
                    sorted_ids[g_sort_base + dest] = static_cast<int32_t>(idx);
                    if (rank % block_size == 0) {
                        const int64_t b = dest / block_size;
                        if (b < blocks_per_group) {
                            expert_ids[g_blk_base + b] = static_cast<int32_t>(e);
                        }
                    }
                }
            }
            written += s_scan[255];
            __syncthreads();
        }
    }
}

template <typename RouteT, typename OffT>
__global__ void moe_permute_count_kernel(
    const RouteT* __restrict__ routes,
    OffT* __restrict__ counts,
    int64_t expanded,
    int64_t num_experts) {
    __shared__ int64_t s_sum[256];
    for (int64_t e = static_cast<int64_t>(blockIdx.x); e < num_experts; e += gridDim.x) {
        int64_t local = 0;
        for (int64_t i = threadIdx.x; i < expanded; i += blockDim.x) {
            if (static_cast<int64_t>(routes[i]) == e) ++local;
        }
        s_sum[threadIdx.x] = local;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) counts[e] = static_cast<OffT>(s_sum[0]);
        __syncthreads();
    }
}

template <typename OffT>
__global__ void moe_permute_prefix_kernel(
    OffT* __restrict__ offsets,
    int64_t num_experts) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int64_t acc = 0;
    for (int64_t e = 0; e < num_experts; ++e) {
        const int64_t v = static_cast<int64_t>(offsets[e]);
        offsets[e] = static_cast<OffT>(acc);
        acc += v;
    }
    offsets[num_experts] = static_cast<OffT>(acc);
}

__global__ void moe_permute_init_kernel(
    int32_t* __restrict__ inv_idx,
    int32_t* __restrict__ perm_idx,
    int64_t expanded) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < expanded;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        inv_idx[i] = -1;
        perm_idx[i] = -1;
    }
}

template <typename RouteT, typename OffT>
__global__ void moe_permute_scatter_kernel(
    const RouteT* __restrict__ routes,
    const OffT* __restrict__ offsets,
    int32_t* __restrict__ inv_idx,
    int32_t* __restrict__ perm_idx,
    int64_t expanded,
    int64_t num_experts) {
    __shared__ int64_t s_scan[256];
    for (int64_t e = static_cast<int64_t>(blockIdx.x); e < num_experts; e += gridDim.x) {
        const int64_t base = static_cast<int64_t>(offsets[e]);
        const int64_t end = static_cast<int64_t>(offsets[e + 1]);
        if (base >= end) continue;
        int64_t written = 0;
        for (int64_t start = 0; start < expanded; start += blockDim.x) {
            const int64_t idx = start + threadIdx.x;
            int64_t hit = (idx < expanded && static_cast<int64_t>(routes[idx]) == e) ? 1 : 0;
            s_scan[threadIdx.x] = hit;
            __syncthreads();
            for (int stride = 1; stride < 256; stride <<= 1) {
                int64_t add = (threadIdx.x >= stride) ? s_scan[threadIdx.x - stride] : 0;
                __syncthreads();
                s_scan[threadIdx.x] += add;
                __syncthreads();
            }
            if (hit) {
                const int64_t pos = base + written + s_scan[threadIdx.x] - 1;
                perm_idx[pos] = static_cast<int32_t>(idx);
                inv_idx[idx] = static_cast<int32_t>(pos);
            }
            written += s_scan[255];
            __syncthreads();
        }
    }
}

template <typename ElemT>
__global__ void moe_permute_gather_rows_kernel(
    const ElemT* __restrict__ src,
    const int32_t* __restrict__ perm_idx,
    ElemT* __restrict__ dst,
    int64_t expanded,
    int64_t hidden,
    int64_t topk,
    int64_t src_off, int64_t src_s0, int64_t src_s1) {
    const int64_t total = expanded * hidden;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t pos = idx / hidden;
        const int64_t col = idx % hidden;
        const int32_t flat = perm_idx[pos];
        if (flat >= 0) {
            const int64_t tok = static_cast<int64_t>(flat) / topk;
            dst[idx] = src[src_off + tok * src_s0 + col * src_s1];
        } else {
            dst[idx] = ElemT(0);
        }
    }
}

}  // namespace jt_moe_routing
"""


@lru_cache(maxsize=64)
def _moe_topk_src(scoring_code, has_bias, has_mask, renorm, ret_src):
    idx_bias = 1 if has_bias else -1
    idx_mask = (2 if has_bias else 1) if has_mask else -1
    bias_t = ("in%d_type" % idx_bias) if has_bias else "float"
    bias_p = ("in%d_p" % idx_bias) if has_bias else "nullptr"
    mask_t = ("in%d_type" % idx_mask) if has_mask else "uint8_t"
    mask_p = ("in%d_p" % idx_mask) if has_mask else "nullptr"
    src_p = "out2_p" if ret_src else "nullptr"
    return (
        r"""
        const int64_t rows = static_cast<int64_t>(data["rows"]);
        const int64_t experts = static_cast<int64_t>(data["experts"]);
        const int32_t k = static_cast<int32_t>(data["k"]);
        const double scaling_factor = static_cast<double>(data["scale"]);
        const int64_t log_off = static_cast<int64_t>(data["log_off"]);
        const int64_t log_s0 = static_cast<int64_t>(data["log_s0"]);
        const int64_t log_s1 = static_cast<int64_t>(data["log_s1"]);
        const int blocks = (rows > 65535) ? 65535 : static_cast<int>(rows);
        if (blocks > 0) {
            jt_moe_routing::moe_topk_kernel<in0_type, __BT__, __MT__, out1_type,
                __SC__, __HB__, __HM__, __RN__, __RS__>
                <<<blocks, 256>>>(
                    in0_p, __BP__, __MP__, out0_p, out1_p, __SP__,
                    rows, experts, k, scaling_factor, log_off, log_s0, log_s1);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__BT__", bias_t)
        .replace("__BP__", bias_p)
        .replace("__MT__", mask_t)
        .replace("__MP__", mask_p)
        .replace("__SP__", src_p)
        .replace("__SC__", str(scoring_code))
        .replace("__HB__", "true" if has_bias else "false")
        .replace("__HM__", "true" if has_mask else "false")
        .replace("__RN__", "true" if renorm else "false")
        .replace("__RS__", "true" if ret_src else "false")
    )


@optional_kernel(
    "nn.moe_topk.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_SUPPORTED_DTYPES,
)
def _moe_topk_cuda(
    logits,
    k,
    *,
    scoring="softmax",
    renormalize=False,
    correction_bias=None,
    scaling_factor=1.0,
    padding_mask=None,
    return_source_indices=False,
    index_dtype="int32",
):
    tensors = [logits]
    if correction_bias is not None:
        tensors.append(correction_bias)
    if padding_mask is not None:
        tensors.append(padding_mask)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    if k > 32:
        return None

    rows, experts = int(logits.shape[0]), int(logits.shape[1])
    if rows <= 0 or experts <= 0:
        return None
    log_root, log_st, log_off = _resolve_input_layout(logits)
    inputs = [log_root]
    has_bias = correction_bias is not None
    has_mask = padding_mask is not None
    if has_bias:
        inputs.append(correction_bias.detach().contiguous())
    if has_mask:
        inputs.append(padding_mask.detach().contiguous())

    scoring_code = {"softmax": 0, "sigmoid": 1, "sqrt_softplus": 2}[scoring]
    shapes = [(rows, k), (rows, k)]
    dtypes = ["float32", index_dtype]
    if return_source_indices:
        shapes.append((rows, k))
        dtypes.append("int32")

    data = {
        "rows": rows,
        "experts": experts,
        "k": k,
        "scale": float(scaling_factor),
        "log_off": log_off,
        "log_s0": log_st[0],
        "log_s1": log_st[1],
    }
    outs = jt.code(
        shapes,
        dtypes,
        inputs,
        cuda_header=_MOE_ROUTING_HEADER,
        cuda_src=_moe_topk_src(scoring_code, has_bias, has_mask, renormalize, return_source_indices),
        data=data,
    )
    return _stop_grad_outputs(tuple(outs))


@lru_cache(maxsize=16)
def _moe_grouped_topk_src(scoring_code, has_bias, renorm):
    bias_t = "in1_type" if has_bias else "float"
    bias_p = "in1_p" if has_bias else "nullptr"
    return (
        r"""
        const int64_t rows = static_cast<int64_t>(data["rows"]);
        const int64_t experts = static_cast<int64_t>(data["experts"]);
        const int32_t num_groups = static_cast<int32_t>(data["num_groups"]);
        const int32_t topk_groups = static_cast<int32_t>(data["topk_groups"]);
        const int32_t k = static_cast<int32_t>(data["k"]);
        const double scaling_factor = static_cast<double>(data["scale"]);
        const int64_t sc_off = static_cast<int64_t>(data["sc_off"]);
        const int64_t sc_s0 = static_cast<int64_t>(data["sc_s0"]);
        const int64_t sc_s1 = static_cast<int64_t>(data["sc_s1"]);
        const int blocks = (rows > 65535) ? 65535 : static_cast<int>(rows);
        if (blocks > 0) {
            jt_moe_routing::moe_grouped_topk_kernel<in0_type, __BT__, __SC__, __HB__, __RN__>
                <<<blocks, 256>>>(
                    in0_p, __BP__, out0_p, out1_p,
                    rows, experts, num_groups, topk_groups, k, scaling_factor,
                    sc_off, sc_s0, sc_s1);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__BT__", bias_t)
        .replace("__BP__", bias_p)
        .replace("__SC__", str(scoring_code))
        .replace("__HB__", "true" if has_bias else "false")
        .replace("__RN__", "true" if renorm else "false")
    )


@optional_kernel(
    "nn.moe_grouped_topk.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_SUPPORTED_DTYPES,
)
def _moe_grouped_topk_cuda(
    scores,
    k,
    *,
    num_groups=1,
    topk_groups=1,
    scoring="probability",
    correction_bias=None,
    renormalize=False,
    scaling_factor=1.0,
):
    tensors = [scores] if correction_bias is None else [scores, correction_bias]
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    if k > 32 or num_groups > 256:
        return None

    rows, experts = int(scores.shape[0]), int(scores.shape[1])
    if rows <= 0 or experts <= 0:
        return None
    sc_root, sc_st, sc_off = _resolve_input_layout(scores)
    inputs = [sc_root]
    has_bias = correction_bias is not None
    if has_bias:
        inputs.append(correction_bias.detach().contiguous())

    scoring_code = 0 if scoring == "probability" else 1
    data = {
        "rows": rows,
        "experts": experts,
        "num_groups": num_groups,
        "topk_groups": topk_groups,
        "k": k,
        "scale": float(scaling_factor),
        "sc_off": sc_off,
        "sc_s0": sc_st[0],
        "sc_s1": sc_st[1],
    }
    weights, indices = jt.code(
        [(rows, k), (rows, k)],
        ["float32", "int32"],
        inputs,
        cuda_header=_MOE_ROUTING_HEADER,
        cuda_src=_moe_grouped_topk_src(scoring_code, has_bias, renormalize),
        data=data,
    )
    return _stop_grad_outputs((weights, indices))


@lru_cache(maxsize=16)
def _moe_hash_route_src(scoring_code, has_mask, renorm):
    mask_t = "in3_type" if has_mask else "uint8_t"
    mask_p = "in3_p" if has_mask else "nullptr"
    return (
        r"""
        const int64_t rows = static_cast<int64_t>(data["rows"]);
        const int64_t experts = static_cast<int64_t>(data["experts"]);
        const int64_t vocab = static_cast<int64_t>(data["vocab"]);
        const int64_t k = static_cast<int64_t>(data["k"]);
        const double scaling_factor = static_cast<double>(data["scale"]);
        const int64_t log_off = static_cast<int64_t>(data["log_off"]);
        const int64_t log_s0 = static_cast<int64_t>(data["log_s0"]);
        const int64_t log_s1 = static_cast<int64_t>(data["log_s1"]);
        if (rows > 0) {
            const int64_t raw_b = (rows + 255) / 256;
            const int blocks = (raw_b > 65535) ? 65535 : static_cast<int>(raw_b);
            jt_moe_routing::moe_hash_route_kernel<in0_type, in1_type, in2_type, __MT__,
                __SC__, __HM__, __RN__>
                <<<blocks, 256>>>(
                    in0_p, in1_p, in2_p, __MP__, out0_p, out1_p,
                    rows, experts, vocab, k, scaling_factor,
                    log_off, log_s0, log_s1);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__MT__", mask_t)
        .replace("__MP__", mask_p)
        .replace("__SC__", str(scoring_code))
        .replace("__HM__", "true" if has_mask else "false")
        .replace("__RN__", "true" if renorm else "false")
    )


@optional_kernel(
    "nn.moe_hash_route.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_SUPPORTED_DTYPES,
)
def _moe_hash_route_cuda(
    logits,
    token_ids,
    expert_table,
    *,
    scoring="sqrt_softplus",
    renormalize=False,
    scaling_factor=1.0,
    padding_mask=None,
):
    tensors = [logits, token_ids, expert_table]
    if padding_mask is not None:
        tensors.append(padding_mask)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None

    rows, experts = int(logits.shape[0]), int(logits.shape[1])
    vocab, k = int(expert_table.shape[0]), int(expert_table.shape[1])
    if rows <= 0 or experts <= 0 or vocab <= 0 or k <= 0:
        return None
    log_root, log_st, log_off = _resolve_input_layout(logits)
    inputs = [log_root, token_ids.detach().contiguous(), expert_table.detach().contiguous()]
    has_mask = padding_mask is not None
    if has_mask:
        inputs.append(padding_mask.detach().contiguous())

    scoring_code = {"identity": 0, "sigmoid": 1, "sqrt_softplus": 2}[scoring]
    idx_dtype = _jittor_dtype_name(expert_table.dtype)
    data = {
        "rows": rows,
        "experts": experts,
        "vocab": vocab,
        "k": k,
        "scale": float(scaling_factor),
        "log_off": log_off,
        "log_s0": log_st[0],
        "log_s1": log_st[1],
    }
    weights, indices = jt.code(
        [(rows, k), (rows, k)],
        ["float32", idx_dtype],
        inputs,
        cuda_header=_MOE_ROUTING_HEADER,
        cuda_src=_moe_hash_route_src(scoring_code, has_mask, renormalize),
        data=data,
    )
    return _stop_grad_outputs((weights, indices))


@lru_cache(maxsize=2)
def _moe_batched_align_src():
    return r"""
        const int64_t num_experts = static_cast<int64_t>(data["num_experts"]);
        const int64_t max_tokens = static_cast<int64_t>(data["max_tokens"]);
        const int64_t block_size = static_cast<int64_t>(data["block_size"]);
        const int64_t capacity = static_cast<int64_t>(data["capacity"]);
        const int64_t num_blocks = static_cast<int64_t>(data["num_blocks"]);
        const int32_t sentinel = static_cast<int32_t>(num_experts * max_tokens);
        jt_moe_routing::moe_batched_align_prefix_kernel<in0_type, out3_type><<<1, 1>>>(
            in0_p, out3_p, out2_p, num_experts, max_tokens, block_size);
        CHECK(cudaGetLastError() == cudaSuccess);
        const int64_t limit = (capacity > num_blocks) ? capacity : num_blocks;
        if (limit > 0) {
            const int64_t raw_init = (limit + 255) / 256;
            const int init_blocks = (raw_init > 65535) ? 65535 : static_cast<int>(raw_init);
            jt_moe_routing::moe_batched_align_init_kernel<<<init_blocks, 256>>>(
                out0_p, out1_p, sentinel, capacity, num_blocks);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        if (max_tokens > 0 && num_experts > 0) {
            const int e_blocks = (num_experts > 65535) ? 65535 : static_cast<int>(num_experts);
            jt_moe_routing::moe_batched_align_populate_kernel<in0_type, out3_type><<<e_blocks, 256>>>(
                in0_p, out3_p, out0_p, out1_p, num_experts, max_tokens, block_size);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
    """


@optional_kernel(
    "nn.moe_batched_align_block_size.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_SUPPORTED_DTYPES,
)
def _moe_batched_align_block_size_cuda(expert_num_tokens, max_tokens_per_batch, block_size):
    if not isinstance(expert_num_tokens, jt.Var):
        return None
    if _output_requires_grad((expert_num_tokens,)):
        return None
    if not _same_cuda_device((expert_num_tokens,)):
        return None
    num_experts = int(expert_num_tokens.shape[0])
    blocks_per_expert = (max_tokens_per_batch + block_size - 1) // block_size
    capacity = num_experts * blocks_per_expert * block_size
    num_blocks = capacity // block_size
    if capacity <= 0:
        return None

    data = {
        "num_experts": num_experts,
        "max_tokens": max_tokens_per_batch,
        "block_size": block_size,
        "capacity": capacity,
        "num_blocks": num_blocks,
    }
    sorted_ids, expert_ids, total, _ = jt.code(
        [(capacity,), (num_blocks,), (1,), (num_experts,)],
        ["int32", "int32", "int32", "int64"],
        [expert_num_tokens.detach().contiguous()],
        cuda_header=_MOE_ROUTING_HEADER,
        cuda_src=_moe_batched_align_src(),
        data=data,
    )
    return _stop_grad_outputs((sorted_ids, expert_ids, total))


@lru_cache(maxsize=16)
def _moe_grouped_align_src(has_en, has_act, has_map):
    idx = 2
    if has_en:
        en_t, en_p = "in%d_type" % idx, "in%d_p" % idx
        idx += 1
    else:
        en_t, en_p = "int32_t", "nullptr"
    if has_act:
        act_t, act_p = "in%d_type" % idx, "in%d_p" % idx
        idx += 1
    else:
        act_t, act_p = "int32_t", "nullptr"
    if has_map:
        map_t, map_p = "in%d_type" % idx, "in%d_p" % idx
    else:
        map_t, map_p = "int32_t", "nullptr"

    return (
        r"""
        const int64_t n = static_cast<int64_t>(data["n"]);
        const int64_t topk = static_cast<int64_t>(data["topk"]);
        const int64_t num_experts = static_cast<int64_t>(data["num_experts"]);
        const int64_t block_size = static_cast<int64_t>(data["block_size"]);
        const int64_t num_groups = static_cast<int64_t>(data["num_groups"]);
        const int64_t cap_per_group = static_cast<int64_t>(data["cap_per_group"]);
        const int64_t blocks_per_group = static_cast<int64_t>(data["blocks_per_group"]);
        const int64_t active_len = static_cast<int64_t>(data["active_len"]);
        const int64_t pairs = num_groups * num_experts;
        const int pair_blocks = (pairs > 65535) ? 65535 : static_cast<int>(pairs);
        if (pair_blocks > 0) {
            jt_moe_routing::moe_grouped_align_count_kernel<
                in0_type, in1_type, __ET__, __AT__, __MT__, out3_type, __HE__, __HA__, __HM__>
                <<<pair_blocks, 256>>>(
                    in0_p, in1_p, __EP__, __AP__, __MP__, out3_p,
                    n, topk, num_experts, block_size, num_groups, active_len);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        const int64_t raw_g = (num_groups + 255) / 256;
        const int g_blocks = (raw_g > 65535) ? 65535 : static_cast<int>(raw_g);
        if (g_blocks > 0) {
            jt_moe_routing::moe_grouped_align_prefix_kernel<out3_type><<<g_blocks, 256>>>(
                out3_p, out2_p, num_groups, num_experts);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        const int64_t total_sorted = num_groups * cap_per_group;
        const int64_t total_blocks = num_groups * blocks_per_group;
        const int64_t limit = (total_sorted > total_blocks) ? total_sorted : total_blocks;
        if (limit > 0) {
            const int64_t raw_init = (limit + 255) / 256;
            const int init_blocks = (raw_init > 65535) ? 65535 : static_cast<int>(raw_init);
            jt_moe_routing::moe_grouped_align_init_kernel<<<init_blocks, 256>>>(
                out0_p, out1_p, static_cast<int32_t>(n), total_sorted, total_blocks);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        if (n > 0 && pair_blocks > 0) {
            jt_moe_routing::moe_grouped_align_populate_kernel<
                in0_type, in1_type, __ET__, __AT__, __MT__, out3_type, __HE__, __HA__, __HM__>
                <<<pair_blocks, 256>>>(
                    in0_p, in1_p, __EP__, __AP__, __MP__, out3_p, out0_p, out1_p,
                    n, topk, num_experts, block_size, num_groups,
                    cap_per_group, blocks_per_group, active_len);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__ET__", en_t)
        .replace("__EP__", en_p)
        .replace("__AT__", act_t)
        .replace("__AP__", act_p)
        .replace("__MT__", map_t)
        .replace("__MP__", map_p)
        .replace("__HE__", "true" if has_en else "false")
        .replace("__HA__", "true" if has_act else "false")
        .replace("__HM__", "true" if has_map else "false")
    )


@optional_kernel(
    "nn.moe_grouped_align_block_size.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_SUPPORTED_DTYPES,
)
def _moe_grouped_align_block_size_cuda(
    topk_ids,
    group_ids,
    num_experts,
    block_size,
    num_groups,
    *,
    enabled_groups=None,
    active_groups=None,
    expert_map=None,
):
    tensors = [topk_ids, group_ids]
    if enabled_groups is not None:
        tensors.append(enabled_groups)
    if active_groups is not None:
        tensors.append(active_groups)
    if expert_map is not None:
        tensors.append(expert_map)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None

    tokens, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    n = tokens * topk
    if n <= 0:
        return None
    cap_per_group = min(n + num_experts * (block_size - 1), n * block_size)
    blocks_per_group = (cap_per_group + block_size - 1) // block_size

    inputs = [
        topk_ids.detach().reshape((-1,)).contiguous(),
        group_ids.detach().contiguous(),
    ]
    has_en = enabled_groups is not None
    has_act = active_groups is not None
    has_map = expert_map is not None
    if has_en:
        inputs.append(enabled_groups.detach().contiguous())
    if has_act:
        inputs.append(active_groups.detach().contiguous())
    if has_map:
        inputs.append(expert_map.detach().contiguous())

    data = {
        "n": n,
        "topk": topk,
        "num_experts": num_experts,
        "block_size": block_size,
        "num_groups": num_groups,
        "cap_per_group": cap_per_group,
        "blocks_per_group": blocks_per_group,
        "active_len": int(active_groups.shape[0]) if has_act else 0,
    }
    sorted_ids, expert_ids, totals, _ = jt.code(
        [
            (num_groups, cap_per_group),
            (num_groups, blocks_per_group),
            (num_groups,),
            (num_groups, num_experts),
        ],
        ["int32", "int32", "int32", "int64"],
        inputs,
        cuda_header=_MOE_ROUTING_HEADER,
        cuda_src=_moe_grouped_align_src(has_en, has_act, has_map),
        data=data,
    )
    return _stop_grad_outputs((sorted_ids, expert_ids, totals))


@lru_cache(maxsize=2)
def _moe_permute_src():
    return r"""
        const int64_t expanded = static_cast<int64_t>(data["expanded"]);
        const int64_t hidden = static_cast<int64_t>(data["hidden"]);
        const int64_t topk = static_cast<int64_t>(data["topk"]);
        const int64_t num_experts = static_cast<int64_t>(data["num_experts"]);
        const int64_t src_off = static_cast<int64_t>(data["src_off"]);
        const int64_t src_s0 = static_cast<int64_t>(data["src_s0"]);
        const int64_t src_s1 = static_cast<int64_t>(data["src_s1"]);
        const int e_blocks = (num_experts > 65535) ? 65535 : static_cast<int>(num_experts);
        if (e_blocks > 0) {
            jt_moe_routing::moe_permute_count_kernel<in1_type, out1_type><<<e_blocks, 256>>>(
                in1_p, out1_p, expanded, num_experts);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        jt_moe_routing::moe_permute_prefix_kernel<out1_type><<<1, 1>>>(out1_p, num_experts);
        CHECK(cudaGetLastError() == cudaSuccess);
        if (expanded > 0) {
            const int64_t raw_i = (expanded + 255) / 256;
            const int i_blocks = (raw_i > 65535) ? 65535 : static_cast<int>(raw_i);
            jt_moe_routing::moe_permute_init_kernel<<<i_blocks, 256>>>(out2_p, out3_p, expanded);
            CHECK(cudaGetLastError() == cudaSuccess);
            if (e_blocks > 0) {
                jt_moe_routing::moe_permute_scatter_kernel<in1_type, out1_type><<<e_blocks, 256>>>(
                    in1_p, out1_p, out2_p, out3_p, expanded, num_experts);
                CHECK(cudaGetLastError() == cudaSuccess);
            }
            const int64_t total = expanded * hidden;
            if (total > 0) {
                const int64_t raw_g = (total + 255) / 256;
                const int g_blocks = (raw_g > 65535) ? 65535 : static_cast<int>(raw_g);
                jt_moe_routing::moe_permute_gather_rows_kernel<in0_type><<<g_blocks, 256>>>(
                    in0_p, out3_p, out0_p, expanded, hidden, topk, src_off, src_s0, src_s1);
                CHECK(cudaGetLastError() == cudaSuccess);
            }
        }
    """


@optional_kernel(
    "nn.moe_permute.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=_ALL_SUPPORTED_DTYPES,
)
def _moe_permute_cuda(x, topk_ids, num_experts, *, stable=True):
    tensors = (x, topk_ids)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    topk = int(topk_ids.shape[1])
    expanded = tokens * topk
    if expanded <= 0 or hidden <= 0:
        return None

    x_root, x_st, x_off = _resolve_input_layout(x)
    routes_flat = topk_ids.detach().reshape((-1,)).contiguous()
    data = {
        "expanded": expanded,
        "hidden": hidden,
        "topk": topk,
        "num_experts": num_experts,
        "src_off": x_off,
        "src_s0": x_st[0],
        "src_s1": x_st[1],
    }
    perm_x, offsets, inv_idx, perm_idx = jt.code(
        [(expanded, hidden), (num_experts + 1,), (tokens, topk), (expanded,)],
        [_jittor_dtype_name(x.dtype), "int64", "int32", "int32"],
        [x_root, routes_flat],
        cuda_header=_MOE_ROUTING_HEADER,
        cuda_src=_moe_permute_src(),
        data=data,
    )
    return _stop_grad_outputs((perm_x, offsets, inv_idx, perm_idx))
