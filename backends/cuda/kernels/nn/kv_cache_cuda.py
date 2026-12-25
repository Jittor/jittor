"""Private CUDA inference kernels for paged KV caches."""
from functools import lru_cache

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source


@optional_kernel("nn.reshape_and_cache_cuda", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes={"float16", "bfloat16", "float32", "int32", "int64"})
def _reshape_and_cache_cuda(key, value, kv_cache, slot_mapping):
    """Scatter ``key`` and ``value`` into a V1 paged KV cache in place."""
    tensors = (key, value, kv_cache, slot_mapping)
    if not all(isinstance(tensor, jt.Var) for tensor in tensors):
        return None
    if _output_requires_grad(key, value, kv_cache, slot_mapping):
        return None
    try:
        key_shape = tuple(int(size) for size in key.shape)
        value_shape = tuple(int(size) for size in value.shape)
        cache_shape = tuple(int(size) for size in kv_cache.shape)
    except Exception:
        return None
    if len(key_shape) != 3 or value_shape != key_shape or len(cache_shape) != 5:
        return None
    if cache_shape[1] != 2 or cache_shape[3:] != key_shape[1:]:
        return None
    if int(slot_mapping.numel()) < key_shape[0]:
        return None
    value_dtypes = {_jittor_dtype_name(tensor.dtype) for tensor in (key, value, kv_cache)}
    if len(value_dtypes) != 1 or value_dtypes.pop() not in (
        "float16", "bfloat16", "float32"
    ):
        return None
    if _jittor_dtype_name(slot_mapping.dtype) not in ("int32", "int64"):
        return None

    cuda_src = cached_source(r"""
    __global__ static void reshape_and_cache(
            const in0_type* key, const in1_type* value,
            const in2_type* slots, out0_type* cache, int64_t total) {
        int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        int64_t stride = (int64_t)blockDim.x * gridDim.x;
        for (; index < total; index += stride) {
            int64_t token = index / %(token_stride)d;
            int slot = (int)slots[token];
            if (slot < 0 || slot >= %(slot_capacity)d) continue;
            int block = slot / %(block_size)d;
            int offset = slot %% %(block_size)d;
            int64_t within_token = index - token * %(token_stride)d;
            int64_t key_index =
                (((int64_t)block * 2 * %(block_size)d + offset)
                 * %(token_stride)d) + within_token;
            int64_t value_index = key_index +
                (int64_t)%(block_size)d * %(token_stride)d;
            cache[key_index] = out0_type(key[index]);
            cache[value_index] = out0_type(value[index]);
        }
    }
    int64_t total = in0->num;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    if (total) reshape_and_cache<<<blocks, threads>>>(
        in0_p, in1_p, in2_p, out0_p, total);
    CHECK(0 == cudaGetLastError());
    """, {
        "block_size": cache_shape[2],
        "slot_capacity": cache_shape[0] * cache_shape[2],
        "token_stride": key_shape[1] * key_shape[2],
    })
    jt.code([key, value, slot_mapping], [kv_cache], cuda_src=cuda_src)
    return _stop_grad_outputs(kv_cache)


@optional_kernel("nn.paged_attention_decode_cuda", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes={"float16", "bfloat16", "float32", "int32", "int64"})
def _paged_attention_decode_cuda(
    query,
    kv_cache,
    seq_lens,
    block_table,
    softmax_scale,
):
    """Decode one token per request from a V1 paged KV cache."""
    tensors = (query, kv_cache, seq_lens, block_table)
    for tensor in tensors:
        if not isinstance(tensor, jt.Var):
            return None
    if _output_requires_grad(tensors):
        return None
    try:
        query_shape = query.shape
        cache_shape = kv_cache.shape
        table_shape = block_table.shape
        scale = float(softmax_scale)
    except Exception:
        return None
    if len(query_shape) != 3 or len(cache_shape) != 5 or len(table_shape) != 2:
        return None
    requests, query_heads, head_dim = query_shape
    if cache_shape[1] != 2 or cache_shape[4] != head_dim:
        return None
    kv_heads = cache_shape[3]
    if (
        requests <= 0
        or query_heads <= 0
        or kv_heads <= 0
        or cache_shape[2] <= 0
        or query_heads % kv_heads
        or head_dim <= 0
        or head_dim > 256
    ):
        return None
    if table_shape[0] != requests or int(seq_lens.numel()) < requests:
        return None
    dtype = _jittor_dtype_name(query.dtype)
    if dtype != _jittor_dtype_name(kv_cache.dtype) or dtype not in (
        "float16", "bfloat16", "float32"
    ):
        return None
    if _jittor_dtype_name(seq_lens.dtype) not in ("int32", "int64"):
        return None
    if _jittor_dtype_name(block_table.dtype) not in ("int32", "int64"):
        return None
    if not (scale > 0 and scale < float("inf")):
        return None

    cuda_src = _decode_source(query_heads, kv_heads, head_dim, cache_shape[2], dtype, scale)
    return _stop_grad_outputs(
        jt.code(query_shape, query.dtype, tensors, cuda_src=cuda_src))


@lru_cache(maxsize=128)
def _decode_source(query_heads, kv_heads, head_dim, block_size, dtype, scale):
    """Cache by layer parameters only. Batch and table extents are runtime inputs."""
    return r"""
    __device__ __forceinline__ int decode_dim(int lane, int i) {
        // Each group of four registers covers 128 channels. Smaller tails
        // use a striped scalar load, so even a one-channel head is valid.
        constexpr int FULL = (%(head_dim)d / 128) * 4;
        return i < FULL ? (i / 4) * 128 + lane * 4 + i %% 4 : i * 32 + lane;
    }

    __device__ __forceinline__ void decode_load(const in0_type* src, float* dst, int lane) {
        constexpr int D = %(head_dim)d;
        constexpr int FULL = (D / 128) * 4;
        using Pack = %(pack)s;
        #pragma unroll
        for (int i = 0; i < FULL; i += 4) {
            const in0_type* p = src + decode_dim(lane, i);
            in0_type values[4];
            if (D %% 4 == 0 && (reinterpret_cast<uintptr_t>(p) & (sizeof(Pack) - 1)) == 0) {
                Pack packed = *reinterpret_cast<const Pack*>(p);
                memcpy(values, &packed, sizeof(packed));
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) values[j] = p[j];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst[i + j] = static_cast<float>(values[j]);
        }
        #pragma unroll
        for (int i = FULL; i < (D + 31) / 32; ++i) {
            int d = decode_dim(lane, i);
            dst[i] = d < D ? static_cast<float>(src[d]) : 0.0f;
        }
    }

    __global__ static void paged_attention_decode(
            const in0_type* __restrict__ query, const in1_type* __restrict__ cache,
            const in2_type* seq_lens, const in3_type* block_table,
            out0_type* output, int requests, int max_blocks) {
        constexpr int HEAD_DIM = %(head_dim)d;
        constexpr int ELEMS = (HEAD_DIM + 31) / 32;
        constexpr int NUM_WARPS = 8;
        constexpr int BLOCK_SIZE = %(block_size)d;
        constexpr int64_t KV_STRIDE = %(kv_heads)d * HEAD_DIM;
        int request = blockIdx.x / %(query_heads)d;
        if (request >= requests) return;
        int kv_head = (blockIdx.x %% %(query_heads)d) / %(head_repeat)d;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        int seq_len = (int)seq_lens[request];
        int64_t query_base = (int64_t)blockIdx.x * HEAD_DIM;
        const in3_type* row = block_table + (int64_t)request * max_blocks;
        // A singleton softmax is exactly one. Empty rows never read the table.
        if (seq_len <= 1) {
            if (tid < HEAD_DIM) {
                int64_t value = seq_len == 1 ? ((int64_t)row[0] * 2 + 1)
                    * BLOCK_SIZE * KV_STRIDE + kv_head * HEAD_DIM + tid : 0;
                output[query_base + tid] = seq_len == 1 ? cache[value] : out0_type(0.0f);
            }
            return;
        }

        float w_max = 0.0f, w_den = 0.0f;
        float w_acc[ELEMS] = {};
        float q_reg[ELEMS];
        decode_load(query + query_base, q_reg, lane);
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) q_reg[i] *= %(scale).9ef;

        for (int pos = warp; pos < seq_len; pos += NUM_WARPS) {
            int64_t block = row[pos / BLOCK_SIZE];
            int64_t token = block * 2 * BLOCK_SIZE + pos %% BLOCK_SIZE;
            const in1_type* key = cache + token * KV_STRIDE + kv_head * HEAD_DIM;
            float k[ELEMS], v[ELEMS];
            decode_load(key, k, lane);
            decode_load(key + BLOCK_SIZE * KV_STRIDE, v, lane);
            float score = 0.0f;
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) score += q_reg[i] * k[i];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                score += __shfl_down_sync(0xffffffffu, score, offset);
            score = __shfl_sync(0xffffffffu, score, 0);

            // Initialize from a real logit, including scores below -1e30.
            if (pos == warp) {
                w_max = score;
                w_den = 1.0f;
                #pragma unroll
                for (int i = 0; i < ELEMS; ++i) w_acc[i] = v[i];
            } else {
                float next_max = fmaxf(w_max, score);
                float alpha = expf(w_max - next_max);
                float beta = expf(score - next_max);
                w_den = w_den * alpha + beta;
                w_max = next_max;
                #pragma unroll
                for (int i = 0; i < ELEMS; ++i)
                    w_acc[i] = w_acc[i] * alpha + beta * v[i];
            }
        }

        __shared__ float maxima[NUM_WARPS], den[NUM_WARPS];
        __shared__ float acc[NUM_WARPS][HEAD_DIM];
        if (lane == 0) {
            maxima[warp] = w_max;
            den[warp] = w_den;
        }
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            int d = decode_dim(lane, i);
            if (d < HEAD_DIM) acc[warp][d] = w_acc[i];
        }
        __syncthreads();
        if (tid < HEAD_DIM) {
            // Warp zero is nonempty. Exactly the first min(seq_len, 8)
            // warps have a normalizer and participate in the merge.
            float global_max = maxima[0];
            #pragma unroll
            for (int w = 1; w < NUM_WARPS; ++w)
                if (w < seq_len) global_max = fmaxf(global_max, maxima[w]);
            float total = 0.0f, weighted = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                if (w < seq_len) {
                    float weight = expf(maxima[w] - global_max);
                    total += den[w] * weight;
                    weighted += acc[w][tid] * weight;
                }
            }
            output[query_base + tid] = out0_type(weighted / total);
        }
    }
    int requests = in0_shape0;
    int blocks = requests * %(query_heads)d;
    paged_attention_decode<<<blocks, 256>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, requests, in3_shape1);
    CHECK(0 == cudaGetLastError());
    """ % {
        "block_size": block_size,
        "head_dim": head_dim,
        "head_repeat": query_heads // kv_heads,
        "kv_heads": kv_heads,
        "pack": "float4" if dtype == "float32" else "uint2",
        "query_heads": query_heads,
        "scale": scale,
    }


__all__ = []
