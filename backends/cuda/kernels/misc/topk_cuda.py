"""Fast CUDA top-k for inference and training (small-row register, 1-pass block, and tiled wide)."""

from functools import lru_cache
from math import prod

# Promotion to FP32 is exact for both 16-bit formats. The low mantissa
# bits after promotion cannot distinguish values of the same sign.
_FIRST_RADIX_BIT = {"float32": 0, "float16": 13, "bfloat16": 16}

_JT = None
_DTYPE_NAME = None
_OUTPUT_REQUIRES_GRAD = None


def _bind_jittor():
    global _JT, _DTYPE_NAME, _OUTPUT_REQUIRES_GRAD
    if _JT is None:
        import jittor as jt
        from jittor._core.dtypes import dtype_name
        from jittor._core.flags import _output_requires_grad
        _JT = jt
        _DTYPE_NAME = dtype_name
        _OUTPUT_REQUIRES_GRAD = _output_requires_grad
    return _JT


def supports_wide_topk(x, k, dim=-1, largest=True, sorted=True):
    shape = x.shape
    ndim = len(shape)
    if ndim < 1 or dim not in (-1, ndim - 1):
        return False
    if type(k) is not int or not (1 <= k <= 512):
        return False
    cols = int(shape[-1])
    if not (k <= cols <= 2147483647):
        return False
    rows = x.numel() // cols
    if not (0 < rows <= 2147483647):
        return False
    dtype_name = _DTYPE_NAME
    if dtype_name is None:
        _bind_jittor()
        dtype_name = _DTYPE_NAME
    if dtype_name(x.dtype) not in _FIRST_RADIX_BIT:
        return False
    return True


_HEADER = """
#include <cub/block/block_radix_sort.cuh>
__device__ static inline unsigned order_key(float x) {
    unsigned bits = (x == 0.0f) ? 0u : __float_as_uint(x);
    return isnan(x) ? 0xffffffffu : (bits & 0x80000000u ? ~bits : bits ^ 0x80000000u);
}
__device__ static inline unsigned order_key_desc(float x) {
    if (isnan(x)) return 0xffff0000u;
    unsigned bits = (x == 0.0f) ? 0u : __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
__device__ static inline unsigned order_key_asc(float x) {
    if (isnan(x)) return 0xfffe0000u;
    unsigned bits = (x == 0.0f) ? 0u : __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

template<bool Largest>
__device__ __forceinline__ bool topk_better(unsigned ka, int ia, unsigned kb, int ib) {
    if constexpr (Largest) {
        return (ka > kb) || (ka == kb && ia < ib);
    } else {
        return (ka < kb) || (ka == kb && ia < ib);
    }
}

template<bool Largest>
__device__ __forceinline__ void warp_bitonic_sort32(unsigned& k, int& id, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = (lane & size) != 0;
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned ok = __shfl_xor_sync(0xffffffffu, k, stride);
            const int oid = __shfl_xor_sync(0xffffffffu, id, stride);
            const bool want_better = ((lane & stride) == 0) ? !dir : dir;
            if (topk_better<Largest>(ok, oid, k, id) == want_better) {
                k = ok;
                id = oid;
            }
        }
    }
}

template<bool Largest>
__device__ __forceinline__ void warp_bitonic_merge_top32(
        unsigned& wk, int& wid, unsigned ck, int cid, int lane) {
    warp_bitonic_sort32<Largest>(ck, cid, lane);
    const unsigned rk = __shfl_sync(0xffffffffu, ck, 31 - lane);
    const int rid = __shfl_sync(0xffffffffu, cid, 31 - lane);
    if (topk_better<Largest>(rk, rid, wk, wid)) {
        wk = rk;
        wid = rid;
    }
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const unsigned ok = __shfl_xor_sync(0xffffffffu, wk, stride);
        const int oid = __shfl_xor_sync(0xffffffffu, wid, stride);
        const bool want_better = (lane & stride) == 0;
        if (topk_better<Largest>(ok, oid, wk, wid) == want_better) {
            wk = ok;
            wid = oid;
        }
    }
}

template<bool Largest>
__device__ __forceinline__ unsigned radix_select_key(float x) {
    if constexpr (Largest) {
        return order_key_desc(x);
    } else {
        return ~order_key_asc(x);
    }
}

__device__ __forceinline__ bool radix_win_better(unsigned ka, int ia, unsigned kb, int ib) {
    if (ia == 0x7fffffff) return false;
    if (ib == 0x7fffffff) return true;
    return (ka > kb) || (ka == kb && ia < ib);
}

template<typename T, typename OutIdxT, bool LARGEST, int FIRST_BIT>
__global__ __launch_bounds__(256) void radix_select_topk_k(
    const T* __restrict__ in0_p,
    T* __restrict__ out0_p,
    OutIdxT* __restrict__ out1_p,
    int64_t rows,
    int cols,
    int K
) {
    union SharedBuf {
        unsigned hist[2048];
        struct {
            unsigned keys[512];
            int ids[512];
        } win;
    };
    __shared__ SharedBuf smem;
    __shared__ unsigned s_warp_sums[8];
    __shared__ unsigned s_prefix;
    __shared__ unsigned s_rem_k;
    __shared__ unsigned s_gt_cnt;
    __shared__ unsigned s_gt_pos;
    __shared__ unsigned s_chunk_total;
    __shared__ int s_found;
    __shared__ int s_early_exact;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    constexpr int NUM_PASSES = (FIRST_BIT == 0) ? 3 : 2;

    for (int64_t row = (int64_t)blockIdx.x; row < rows; row += (int64_t)gridDim.x) {
        const T* row_in = in0_p + row * (int64_t)cols;
        unsigned prefix = 0u;
        unsigned prefix_mask = 0u;
        unsigned rem_k = (unsigned)K;
        unsigned gt_cnt = 0u;
        int early_exact = 0;

        #pragma unroll
        for (int pass = 0; pass < NUM_PASSES; ++pass) {
            if (early_exact) break;
            const int shift = (FIRST_BIT == 0)
                ? ((pass == 0) ? 21 : ((pass == 1) ? 10 : 0))
                : ((pass == 0) ? ((FIRST_BIT == 13) ? 8 : 5) : 0);
            const int width = (FIRST_BIT == 0)
                ? ((pass == 2) ? 10 : 11)
                : ((pass == 0) ? 11 : ((FIRST_BIT == 13) ? 8 : 5));
            const int nbins = 1 << width;
            const unsigned bin_mask = (unsigned)(nbins - 1);

            for (int b = tid; b < nbins; b += 256) {
                smem.hist[b] = 0u;
            }
            if (tid == 0) {
                s_found = 0;
                s_early_exact = 0;
            }
            __syncthreads();

            for (int64_t c = tid; c < (int64_t)cols; c += 256) {
                const unsigned skey = radix_select_key<LARGEST>((float)row_in[c]) >> FIRST_BIT;
                if (pass == 0 || ((skey & prefix_mask) == prefix)) {
                    const unsigned bin = (skey >> shift) & bin_mask;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    const unsigned active = __activemask();
                    const unsigned eq_mask = __match_any_sync(active, bin);
                    const int leader = __ffs(eq_mask) - 1;
                    if (lane == leader) {
                        atomicAdd(&smem.hist[bin], (unsigned)__popc(eq_mask));
                    }
#else
                    atomicAdd(&smem.hist[bin], 1u);
#endif
                }
            }
            __syncthreads();

            unsigned running_gt = 0u;
            const int nchunks = (nbins + 255) >> 8;
            for (int ch = 0; ch < nchunks; ++ch) {
                const int rev_idx = (nbins - 1) - (ch * 256 + tid);
                const unsigned c = (rev_idx >= 0) ? smem.hist[rev_idx] : 0u;
                unsigned v = c;
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const unsigned n = __shfl_up_sync(0xffffffffu, v, d);
                    if (lane >= d) v += n;
                }
                if (lane == 31) s_warp_sums[wid] = v;
                __syncthreads();
                if (wid == 0) {
                    unsigned wv = (lane < 8) ? s_warp_sums[lane] : 0u;
                    #pragma unroll
                    for (int d = 1; d < 8; d <<= 1) {
                        const unsigned n = __shfl_up_sync(0xffffffffu, wv, d);
                        if (lane >= d) wv += n;
                    }
                    if (lane < 8) s_warp_sums[lane] = wv;
                }
                __syncthreads();
                const unsigned warp_excl = (wid > 0) ? s_warp_sums[wid - 1] : 0u;
                const unsigned incl = running_gt + warp_excl + v;
                const unsigned excl = incl - c;
                if (rev_idx >= 0 && excl < rem_k && incl >= rem_k) {
                    s_prefix = prefix | ((unsigned)rev_idx << shift);
                    s_gt_cnt = gt_cnt + excl;
                    s_rem_k = rem_k - excl;
                    s_found = 1;
                    if (c == (rem_k - excl)) {
                        s_early_exact = 1;
                    }
                }
                if (tid == 0) {
                    s_chunk_total = s_warp_sums[7];
                }
                __syncthreads();
                if (s_found) break;
                running_gt += s_chunk_total;
            }

            prefix = s_prefix;
            prefix_mask |= (bin_mask << shift);
            gt_cnt = s_gt_cnt;
            rem_k = s_rem_k;
            early_exact = s_early_exact;
            __syncthreads();
        }

        if (tid == 0) {
            s_gt_pos = 0u;
        }
        __syncthreads();

        if (early_exact) {
            for (int64_t c = tid; c < (int64_t)cols; c += 256) {
                const unsigned full_skey = radix_select_key<LARGEST>((float)row_in[c]);
                const unsigned kbits = (full_skey >> FIRST_BIT) & prefix_mask;
                if (kbits >= prefix) {
                    const unsigned pos = atomicAdd(&s_gt_pos, 1u);
                    if (pos < (unsigned)K) {
                        smem.win.keys[pos] = full_skey;
                        smem.win.ids[pos] = (int)c;
                    }
                }
            }
            __syncthreads();
        } else {
            const unsigned need_eq = (unsigned)K - gt_cnt;
            unsigned eq_seen = 0u;
            for (int64_t base = 0; base < (int64_t)cols; base += 256) {
                const int64_t c = base + tid;
                unsigned full_skey = 0u;
                unsigned kbits = 0u;
                int is_eq = 0;
                if (c < (int64_t)cols) {
                    full_skey = radix_select_key<LARGEST>((float)row_in[c]);
                    kbits = full_skey >> FIRST_BIT;
                    if (kbits > prefix) {
                        const unsigned pos = atomicAdd(&s_gt_pos, 1u);
                        if (pos < gt_cnt) {
                            smem.win.keys[pos] = full_skey;
                            smem.win.ids[pos] = (int)c;
                        }
                    } else if (kbits == prefix && eq_seen < need_eq) {
                        is_eq = 1;
                    }
                }
                if (eq_seen < need_eq) {
                    const unsigned wmask = __ballot_sync(0xffffffffu, is_eq);
                    const unsigned w_excl = (unsigned)__popc(wmask & ((1u << lane) - 1u));
                    if (lane == 31) s_warp_sums[wid] = (unsigned)__popc(wmask);
                    __syncthreads();
                    if (wid == 0) {
                        unsigned wv = (lane < 8) ? s_warp_sums[lane] : 0u;
                        #pragma unroll
                        for (int d = 1; d < 8; d <<= 1) {
                            const unsigned n = __shfl_up_sync(0xffffffffu, wv, d);
                            if (lane >= d) wv += n;
                        }
                        if (lane < 8) s_warp_sums[lane] = wv;
                    }
                    __syncthreads();
                    const unsigned b_excl = ((wid > 0) ? s_warp_sums[wid - 1] : 0u) + w_excl;
                    if (is_eq && (eq_seen + b_excl) < need_eq) {
                        const unsigned dst = gt_cnt + eq_seen + b_excl;
                        smem.win.keys[dst] = full_skey;
                        smem.win.ids[dst] = (int)c;
                    }
                    eq_seen += s_warp_sums[7];
                    __syncthreads();
                }
            }
            __syncthreads();
        }

        if (K > 1) {
                int sort_n = 2;
                while (sort_n < K) sort_n <<= 1;
                for (int i = tid + K; i < sort_n; i += 256) {
                    smem.win.keys[i] = 0u;
                    smem.win.ids[i] = 0x7fffffff;
                }
                __syncthreads();
                const int half = sort_n >> 1;
                for (int size = 2; size <= sort_n; size <<= 1) {
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        if (tid < half) {
                            const int mask = stride - 1;
                            const int lo = ((tid & ~mask) << 1) + (tid & mask);
                            const int hi = lo + stride;
                            const unsigned ka = smem.win.keys[lo];
                            const int ia = smem.win.ids[lo];
                            const unsigned kb = smem.win.keys[hi];
                            const int ib = smem.win.ids[hi];
                            const bool asc = ((lo & size) == 0);
                            const bool swap = asc
                                ? radix_win_better(kb, ib, ka, ia)
                                : radix_win_better(ka, ia, kb, ib);
                            if (swap) {
                                smem.win.keys[lo] = kb;
                                smem.win.ids[lo] = ib;
                                smem.win.keys[hi] = ka;
                                smem.win.ids[hi] = ia;
                            }
                        }
                    __syncthreads();
                }
            }
        }

        for (int r = tid; r < K; r += 256) {
            const int id = smem.win.ids[r];
            out0_p[row * (int64_t)K + r] = row_in[id];
            out1_p[row * (int64_t)K + r] = (OutIdxT)id;
        }
        if (row + (int64_t)gridDim.x < rows) {
            __syncthreads();
        }
    }
}
"""

_WARP_SELECT_FWD = """
__global__ static void warp_select_topk(@ARGS_DEF) {
    @PRECALC
    constexpr bool LARGEST = IS_LARGEST;
    constexpr int K = SMALL_K;
    constexpr unsigned PAD = LARGEST ? 0u : 0xffffffffu;
    constexpr int INF_ID = 0x7fffffff;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const long long row = (long long)blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const long long rows = out0_shape0;
    if (row >= rows) return;

    const in0_type* row_in = in0_p + row * (long long)COLUMNS;
    unsigned wk = (lane < COLUMNS) ? ORDER_KEY((float)(row_in[lane])) : PAD;
    int wid = (lane < COLUMNS) ? lane : INF_ID;
    warp_bitonic_sort32<LARGEST>(wk, wid, lane);

    unsigned thresh_k = __shfl_sync(0xffffffffu, wk, K - 1);
    int thresh_id = __shfl_sync(0xffffffffu, wid, K - 1);

    unsigned bk = PAD;
    int bid = INF_ID;

    for (int base = 32; base < COLUMNS; base += 32) {
        const int col = base + lane;
        unsigned ck = PAD;
        int cid = INF_ID;
        bool pass = false;
        if (col < COLUMNS) {
            ck = ORDER_KEY((float)(row_in[col]));
            cid = col;
            pass = topk_better<LARGEST>(ck, cid, thresh_k, thresh_id);
        }
        if (__any_sync(0xffffffffu, pass)) {
            if (__any_sync(0xffffffffu, pass && bid != INF_ID)) {
                warp_bitonic_merge_top32<LARGEST>(wk, wid, bk, bid, lane);
                thresh_k = __shfl_sync(0xffffffffu, wk, K - 1);
                thresh_id = __shfl_sync(0xffffffffu, wid, K - 1);
                bk = PAD;
                bid = INF_ID;
            }
            if (pass) {
                bk = ck;
                bid = cid;
            }
        }
    }
    if (__any_sync(0xffffffffu, bid != INF_ID)) {
        warp_bitonic_merge_top32<LARGEST>(wk, wid, bk, bid, lane);
    }
    if (lane < K) {
        @out0(row, lane) = row_in[wid];
        @out1(row, lane) = (int64_t)wid;
    }
}
const long long _rows = out0_shape0;
const unsigned _blocks = (unsigned)((_rows + 3LL) / 4LL);
if (_blocks > 0) warp_select_topk<<<_blocks, 128>>>(@ARGS);
"""



_RADIX_SELECT_FWD = """
const int64_t _rows = (int64_t)out0_shape0;
const int _cols = (int)in0_shape1;
const int _k = (int)out0_shape1;
const unsigned _blocks = (unsigned)(_rows < 2147483647LL ? _rows : 2147483647LL);
if (_blocks > 0 && _cols > 0 && _k > 0) {
    radix_select_topk_k<in0_type, out1_type, IS_LARGEST, FIRST_RADIX_BIT><<<_blocks, 256>>>(
        in0_p, out0_p, out1_p, _rows, _cols, _k);
    CHECK(0 == cudaGetLastError());
}
"""

_TILE = """
__global__ static void select_tile(@ARGS_DEF) {
    @PRECALC
    using Sort = cub::BlockRadixSort<unsigned, 128, 8, int>;
    __shared__ typename Sort::TempStorage storage;
    int tile = blockIdx.x;
    for (int64_t row = blockIdx.y; row < out0_shape0; row += gridDim.y) {
        unsigned keys[8];
        int ids[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int64_t col = int64_t(tile) * 1024 + threadIdx.x * 8 + j;
            int id = col < COLUMNS ? FETCH_ID : -1;
            ids[j] = id;
            keys[j] = id < 0 ? 0 : order_key(@in0(row, id));
        }
        Sort(storage).SortDescending(keys, ids, FIRST_RADIX_BIT, 32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int rank = threadIdx.x * 8 + j;
            if (rank < SMALL_K) @out0(row, tile*SMALL_K + rank) = ids[j];
        }
        __syncthreads();
    }
}
select_tile<<<dim3((unsigned)(out0_shape1 / SMALL_K), (unsigned)(out0_shape0 < 65535 ? out0_shape0 : 65535)), 128>>>(@ARGS);
"""

_TILE_GEN = """
__global__ static void select_tile_gen(@ARGS_DEF) {
    @PRECALC
    using Sort = cub::BlockRadixSort<unsigned, BLOCK_THREADS, 8, int>;
    __shared__ typename Sort::TempStorage storage;
    int row = blockIdx.x;
    int64_t num_tiles = out0_shape1 / SMALL_K;
    for (int64_t tile = blockIdx.y; tile < num_tiles; tile += gridDim.y) {
        unsigned keys[8];
        int ids[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int64_t col = tile * BLOCK_THREADS * 8 + threadIdx.x * 8 + j;
            int id = col < COLUMNS ? FETCH_ID : -1;
            ids[j] = id;
            keys[j] = id < 0 ? PAD_KEY : ORDER_KEY((float)(@in0(row, id)));
        }
        Sort(storage).SORT_METHOD(keys, ids, FIRST_RADIX_BIT, 32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int rank = threadIdx.x * 8 + j;
            if (rank < SMALL_K) @out0(row, tile * SMALL_K + rank) = ids[j];
        }
        __syncthreads();
    }
}
{
    int64_t _ntiles = out0_shape1 / SMALL_K;
    select_tile_gen<<<dim3((unsigned)out0_shape0, (unsigned)(_ntiles < 65535 ? _ntiles : 65535)), BLOCK_THREADS>>>(@ARGS);
}
"""

_ONE_PASS = """
__global__ static void block_topk_1pass(@ARGS_DEF) {
    @PRECALC
    using Sort = cub::BlockRadixSort<unsigned, BLOCK_THREADS, BLOCK_ITEMS, int>;
    __shared__ typename Sort::TempStorage storage;
    int row = blockIdx.x;
    unsigned keys[BLOCK_ITEMS];
    int ids[BLOCK_ITEMS];
    #pragma unroll
    for (int j = 0; j < BLOCK_ITEMS; ++j) {
        int col = threadIdx.x * BLOCK_ITEMS + j;
        int id = col < COLUMNS ? FETCH_ID : -1;
        ids[j] = id;
        keys[j] = id < 0 ? PAD_KEY : ORDER_KEY((float)(@in0(row, id)));
    }
    Sort(storage).SORT_METHOD(keys, ids, FIRST_RADIX_BIT, 32);
    #pragma unroll
    for (int j = 0; j < BLOCK_ITEMS; ++j) {
        int rank = threadIdx.x * BLOCK_ITEMS + j;
        if (rank < SMALL_K) {
            int id = ids[j];
            @out0(row, rank) = @in0(row, id);
            @out1(row, rank) = (int64_t)id;
        }
    }
}
block_topk_1pass<<<out0_shape0, BLOCK_THREADS>>>(@ARGS);
"""

_ORDER = """
__global__ static void order_winners(@ARGS_DEF) {
    @PRECALC
    __shared__ int ids[32];
    __shared__ float vals[32];
    int lane = threadIdx.x, row = blockIdx.x;
    ids[lane] = -1;
    vals[lane] = 0.f;
    __syncthreads();
    if (lane < K) {
        int id = @in1(row,lane);
        unsigned cutoff = order_key(@in0(row,@in1(row,K-1)));
        bool tail = order_key(@in0(row,id)) == cutoff;
        int slot = 0;
        for (int j = 0; j < K; ++j) {
            int other = @in1(row,j);
            bool other_tail = order_key(@in0(row,other)) == cutoff;
            slot += (other_tail < tail || (other_tail == tail && other < id));
        }
        ids[slot] = id;
        vals[slot] = @in0(row,id);
    }
    // CUDA topk gathers strict winners in input order, then threshold ties.
    // Its small unstable bitonic sort also determines the published tie ranks.
    for (int size = 2; size <= 32; size *= 2) {
        for (int step = size / 2; step; step /= 2) {
            __syncthreads();
            if (lane < 16) {
                int a = 2*lane - (lane & (step-1)), b = a+step;
                float x = vals[a], y = vals[b];
                bool greater = x > y || (isnan(x) && !isnan(y));
                bool ordered = ids[b] == -1 || (ids[a] >= 0 && greater);
                if (ordered == bool(lane & (size/2))) {
                    int t = ids[a]; ids[a] = ids[b]; ids[b] = t;
                    vals[a] = y; vals[b] = x;
                }
            }
        }
    }
    __syncthreads();
    if (lane < K) {
        int id = ids[lane];
        @out0(row,lane) = @in0(row,id);
        @out1(row,lane) = id;
    }
}
order_winners<<<out0_shape0,32>>>(@ARGS);
"""


_GATHER_STABLE = """
__global__ static void gather_stable(@ARGS_DEF) {
    @PRECALC
    int row = blockIdx.x;
    int lane = threadIdx.x;
    if (lane < out0_shape1) {
        int id = @in1(row,lane);
        @out0(row,lane) = @in0(row,id);
        @out1(row,lane) = id;
    }
}
gather_stable<<<out0_shape0,32>>>(@ARGS);
"""


_SMALL_ROW_FWD = """
__global__ static void small_row_topk(@ARGS_DEF) {
    @PRECALC
    long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long rows = out0_shape0;
    if (row >= rows) return;
    const in0_type* row_in = in0_p + row * (long long)COLUMNS;
    unsigned keys[COLUMNS];
    #pragma unroll
    for (int c = 0; c < COLUMNS; ++c) {
        keys[c] = ORDER_KEY((float)(row_in[c]));
    }
    unsigned long long used = 0ULL;
    #pragma unroll
    for (int r = 0; r < SMALL_K; ++r) {
        int best_id = -1;
        unsigned best_key = 0u;
        #pragma unroll
        for (int c = 0; c < COLUMNS; ++c) {
            if (used & (1ULL << c)) continue;
            unsigned kc = keys[c];
            if (best_id < 0 || (kc CMP_OP best_key)) {
                best_id = c;
                best_key = kc;
            }
        }
        used |= (1ULL << best_id);
        @out0(row, r) = row_in[best_id];
        @out1(row, r) = (int64_t)best_id;
    }
}
long long _rows = out0_shape0;
unsigned _blocks = (unsigned)((_rows + 255LL) / 256LL);
small_row_topk<<<_blocks, 256>>>(@ARGS);
"""


_SMALL_ROW_BWD = """
__global__ static void small_row_topk_bwd(@ARGS_DEF) {
    @PRECALC
    long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long rows = out0_shape0;
    if (row >= rows) return;
    out0_type* dx = out0_p + row * (long long)COLUMNS;
    #pragma unroll
    for (int c = 0; c < COLUMNS; ++c) {
        dx[c] = out0_type(0.0f);
    }
    #pragma unroll
    for (int r = 0; r < SMALL_K; ++r) {
        int idx = (int)@in1(row, r);
        if (idx >= 0 && idx < COLUMNS) {
            dx[idx] = out0_type(@in0(row, r));
        }
    }
}
long long _rows = out0_shape0;
unsigned _blocks = (unsigned)((_rows + 255LL) / 256LL);
small_row_topk_bwd<<<_blocks, 256>>>(@ARGS);
"""


_SCATTER_BWD = """
__global__ static void scatter_topk_bwd(@ARGS_DEF) {
    @PRECALC
    long long total = (long long)in0_shape0 * (long long)SMALL_K;
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long tid = (long long)blockIdx.x * (long long)blockDim.x + threadIdx.x;
         tid < total;
         tid += stride) {
        long long row = tid / (long long)SMALL_K;
        int r = (int)(tid - row * (long long)SMALL_K);
        int idx = (int)@in1(row, r);
        if (idx >= 0 && idx < out0_shape1) {
            @out0(row, idx) = out0_type(@in0(row, r));
        }
    }
}
// CodeOp launches on PTDS under the executor's user-stream relay.
CHECK(cudaMemsetAsync(out0_p, 0, out0->size, cudaStreamPerThread) == cudaSuccess);
long long _total = (long long)in0_shape0 * (long long)SMALL_K;
long long _needed = (_total + 255LL) / 256LL;
unsigned _blocks = (unsigned)(_needed < 2147483647LL ? _needed : 2147483647LL);
if (_blocks > 0) scatter_topk_bwd<<<_blocks, 256>>>(@ARGS);
"""


def _small_row_topk_src(cols, k, largest):
    order_fn = "order_key_desc" if largest else "order_key_asc"
    cmp_op = ">" if largest else "<"
    return (
        _SMALL_ROW_FWD
        .replace("COLUMNS", str(cols))
        .replace("SMALL_K", str(k))
        .replace("ORDER_KEY", order_fn)
        .replace("CMP_OP", cmp_op)
    )


def _warp_select_topk_src(cols, k, largest):
    order_fn = "order_key_desc" if largest else "order_key_asc"
    return (
        _WARP_SELECT_FWD
        .replace("IS_LARGEST", "true" if largest else "false")
        .replace("COLUMNS", str(cols))
        .replace("SMALL_K", str(k))
        .replace("ORDER_KEY", order_fn)
    )


@lru_cache(maxsize=256)
def _router_topk_kernel(cols, k, largest):
    jt = _JT or _bind_jittor()
    source = _small_row_topk_src if cols <= 64 else _warp_select_topk_src
    return jt.compile_code(cuda_header=_HEADER, cuda_src=source(cols, k, largest))


@lru_cache(maxsize=256)
def _tile_topk_kernel(cur_cols, has_ids, k, first_radix_bit):
    jt = _JT or _bind_jittor()
    fetch = "@in1(row,col)" if has_ids else "int(col)"
    source = (
        _TILE.replace("COLUMNS", str(cur_cols))
        .replace("FETCH_ID", fetch)
        .replace("SMALL_K", str(k))
        .replace("FIRST_RADIX_BIT", str(first_radix_bit))
    )
    return jt.compile_code(cuda_header=_HEADER, cuda_src=source)


@lru_cache(maxsize=64)
def _order_topk_kernel(k):
    jt = _JT or _bind_jittor()
    # Low-precision winners are already stably ordered by the tile sort.
    if k is None:
        return jt.compile_code(cuda_src=_GATHER_STABLE)
    return jt.compile_code(cuda_header=_HEADER, cuda_src=_ORDER.replace("K", str(k)))


@lru_cache(maxsize=256)
def _tile_gen_topk_kernel(b_threads, cur_cols, has_ids, k, first_radix_bit, largest):
    jt = _JT or _bind_jittor()
    fetch = "@in1(row, col)" if has_ids else "int(col)"
    sort_method = "SortDescending" if largest else "Sort"
    order_fn = "order_key_desc" if largest else "order_key_asc"
    pad_key = "0u" if largest else "0xffff0000u"
    source = (
        _TILE_GEN
        .replace("BLOCK_THREADS", str(b_threads))
        .replace("COLUMNS", str(cur_cols))
        .replace("FETCH_ID", fetch)
        .replace("SMALL_K", str(k))
        .replace("FIRST_RADIX_BIT", str(first_radix_bit))
        .replace("SORT_METHOD", sort_method)
        .replace("ORDER_KEY", order_fn)
        .replace("PAD_KEY", pad_key)
    )
    return jt.compile_code(cuda_header=_HEADER, cuda_src=source)


@lru_cache(maxsize=256)
def _one_pass_topk_kernel(b_threads, b_items, cur_cols, has_ids, k, first_radix_bit, largest):
    jt = _JT or _bind_jittor()
    fetch = "@in1(row, col)" if has_ids else "int(col)"
    sort_method = "SortDescending" if largest else "Sort"
    order_fn = "order_key_desc" if largest else "order_key_asc"
    pad_key = "0u" if largest else "0xffff0000u"
    source = (
        _ONE_PASS
        .replace("BLOCK_THREADS", str(b_threads))
        .replace("BLOCK_ITEMS", str(b_items))
        .replace("COLUMNS", str(cur_cols))
        .replace("FETCH_ID", fetch)
        .replace("SMALL_K", str(k))
        .replace("FIRST_RADIX_BIT", str(first_radix_bit))
        .replace("SORT_METHOD", sort_method)
        .replace("ORDER_KEY", order_fn)
        .replace("PAD_KEY", pad_key)
    )
    return jt.compile_code(cuda_header=_HEADER, cuda_src=source)


@lru_cache(maxsize=32)
def _radix_select_topk_kernel(first_radix_bit, largest):
    jt = _JT or _bind_jittor()
    source = (
        _RADIX_SELECT_FWD
        .replace("FIRST_RADIX_BIT", str(first_radix_bit))
        .replace("IS_LARGEST", "true" if largest else "false")
    )
    return jt.compile_code(cuda_header=_HEADER, cuda_src=source)


def _wide_topk_forward_cuda(x, k, largest=True, sorted=True):
    """Run CUDA top-k forward returning (values, indices) without autograd wrapping."""
    jt = _JT or _bind_jittor()
    dtype_name = _DTYPE_NAME
    orig_shape = tuple(x.shape)
    ndim = len(orig_shape)
    cols = orig_shape[-1]
    rows = prod(orig_shape[:-1]) if ndim > 1 else 1

    x2d = x.contiguous().reshape(rows, cols) if (ndim != 2 or not x._storage_is_contiguous()) else x

    # Small rows use one thread per row, medium rows one warp with a bitonic selection.
    small = cols <= 64 and k <= 16
    if small or (64 < cols <= 4096 and k <= 32 and rows >= 32):
        kernel = _router_topk_kernel(cols, k, bool(largest))
        vals, out_ids = kernel([(rows, k)] * 2, [x.dtype, jt.int64], [x2d])
        if ndim != 2:
            out_shape = orig_shape[:-1] + (k,)
            vals = vals.reshape(out_shape)
            out_ids = out_ids.reshape(out_shape)
        return vals, out_ids

    first_radix_bit = _FIRST_RADIX_BIT[dtype_name(x.dtype)]

    # Preserve exact legacy wide-2D path for wide vocab top-k.
    if ndim == 2 and largest and sorted and k <= 32 and rows <= 65535 and cols >= 20000:
        ids = None
        cur_cols = cols
        while True:
            tiles = (cur_cols + 1023) // 1024
            inputs = [x2d] if ids is None else [x2d, ids]
            kernel = _tile_topk_kernel(cur_cols, ids is not None, k, first_radix_bit)
            ids = kernel((rows, tiles * k), jt.int32, inputs)
            if tiles == 1:
                break
            cur_cols = tiles * k
        kernel = _order_topk_kernel(None if first_radix_bit else k)
        return tuple(kernel([(rows, k)] * 2, [x.dtype, jt.int64], [x2d, ids]))

    # Single-pass 11-bit SMEM radix-select: 1 kernel launch, zero global temp VRAM.
    # Wins by 1.1x-2.3x over 2-stage tiled CUB for 1024 < cols <= 4096 (all dtypes)
    # and up to cols <= 8192 for FP32 k <= 64 (e.g. official op_sort_topk_fp32);
    # wider rows stay on multi-tile CUB so each row splits across multiple CTAs.
    max_radix_cols = 8192 if (first_radix_bit == 0 and k <= 64) else 4096
    if 1024 < cols <= max_radix_cols and k <= 512 and (rows >= 8 or cols <= 4096):
        kernel = _radix_select_topk_kernel(first_radix_bit, bool(largest))
        vals, out_ids = kernel([(rows, k)] * 2, [x.dtype, jt.int64], [x2d])
        if ndim != 2:
            out_shape = orig_shape[:-1] + (k,)
            vals = vals.reshape(out_shape)
            out_ids = out_ids.reshape(out_shape)
        return vals, out_ids

    ids = None
    cur_cols = cols
    # Each tile keeps at most a quarter of its slots. Even with a padded
    # tail, ceil(n / width) * k is strictly smaller than n for n > width.
    tile_threads = 128 if k <= 256 else 256
    tile_width = tile_threads * 8
    while cur_cols > tile_width:
        tiles = (cur_cols + tile_width - 1) // tile_width
        inputs = [x2d] if ids is None else [x2d, ids]
        kernel = _tile_gen_topk_kernel(tile_threads, cur_cols, ids is not None, k, first_radix_bit, bool(largest))
        ids = kernel((rows, tiles * k), jt.int32, inputs)
        cur_cols = tiles * k

    if cur_cols <= 256:
        b_threads, b_items = 64, 4
    elif cur_cols <= 512:
        b_threads, b_items = 128, 4
    elif cur_cols <= 1024:
        b_threads, b_items = 128, 8
    else:
        b_threads, b_items = 256, 8

    inputs = [x2d] if ids is None else [x2d, ids]
    kernel = _one_pass_topk_kernel(b_threads, b_items, cur_cols, ids is not None, k, first_radix_bit, bool(largest))
    vals, out_ids = kernel([(rows, k)] * 2, [x.dtype, jt.int64], inputs)
    if ndim != 2:
        out_shape = orig_shape[:-1] + (k,)
        vals = vals.reshape(out_shape)
        out_ids = out_ids.reshape(out_shape)
    return vals, out_ids


@lru_cache(maxsize=128)
def _topk_training_cuda_cls(cols, k, largest, sorted_flag):
    jt = _JT or _bind_jittor()
    if cols <= 64:
        bwd_src = (
            _SMALL_ROW_BWD
            .replace("COLUMNS", str(cols))
            .replace("SMALL_K", str(k))
        )
    else:
        bwd_src = _SCATTER_BWD.replace("SMALL_K", str(k))

    class TopKTrainingCUDA(jt.Function):
        def execute(self, x):
            self.orig_shape = tuple(int(s) for s in x.shape)
            self.x_dtype = x.dtype
            vals, out_ids = _wide_topk_forward_cuda(x, k, largest=largest, sorted=sorted_flag)
            out_ids = out_ids.stop_grad()
            self.saved_ids = out_ids
            return vals

        def grad(self, grad_vals):
            if grad_vals is None:
                return None
            orig_shape = self.orig_shape
            ndim = len(orig_shape)
            rows = prod(orig_shape[:-1]) if ndim > 1 else 1
            gv = grad_vals
            if gv.dtype != self.x_dtype:
                gv = gv.cast(self.x_dtype)
            gv2d = gv.contiguous().reshape(rows, k) if (ndim != 2 or not gv._storage_is_contiguous()) else gv
            ids2d = (
                self.saved_ids.contiguous().reshape(rows, k)
                if (ndim != 2 or not self.saved_ids._storage_is_contiguous())
                else self.saved_ids
            )
            dx2d = jt.code(
                (rows, cols), self.x_dtype, [gv2d, ids2d],
                cuda_src=bwd_src,
            )
            return dx2d.reshape(orig_shape) if ndim != 2 else dx2d

    return TopKTrainingCUDA


def wide_topk_cuda(x, k, dim=-1, largest=True, sorted=True):
    """Fast CUDA top-k: register small-row, 1-pass block, or tiled wide; supports autograd."""
    output_requires_grad = _OUTPUT_REQUIRES_GRAD
    if output_requires_grad is None:
        _bind_jittor()
        output_requires_grad = _OUTPUT_REQUIRES_GRAD
    if output_requires_grad(x):
        cols = int(x.shape[-1])
        ctx = _topk_training_cuda_cls(cols, int(k), bool(largest), bool(sorted))()._new_call_context()
        vals = ctx._run_call(x)
        return vals, ctx.saved_ids
    return _wide_topk_forward_cuda(x, k, largest=largest, sorted=sorted)
