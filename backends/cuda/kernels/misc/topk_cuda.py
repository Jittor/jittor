"""Fast block-radix top-k for CUDA inference rows (1-pass small/medium and tiled wide)."""

from math import prod

# Promotion to FP32 is exact for both 16-bit formats. The low mantissa
# bits after promotion cannot distinguish values of the same sign.
_FIRST_RADIX_BIT = {"float32": 0, "float16": 13, "bfloat16": 16}


def supports_wide_topk(x, k, dim=-1, largest=True, sorted=True):
    from jittor._core.dtypes import dtype_name
    from jittor._core.flags import _output_requires_grad

    ndim = len(x.shape)
    if ndim < 1 or dim not in (-1, ndim - 1):
        return False
    if type(k) is not int or not (1 <= k <= 64):
        return False
    cols = int(x.shape[-1])
    if not (max(32, k) <= cols <= 2147483647):
        return False
    rows = prod(int(s) for s in x.shape[:-1]) if ndim > 1 else 1
    if not (0 < rows <= 2147483647):
        return False
    if dtype_name(x.dtype) not in _FIRST_RADIX_BIT:
        return False
    if _output_requires_grad(x):
        return False
    return True


_HEADER = """
#include <cub/block/block_radix_sort.cuh>
__device__ static inline unsigned order_key(float x) {
    unsigned bits = __float_as_uint(x);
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
"""

_TILE = """
__global__ static void select_tile(@ARGS_DEF) {
    @PRECALC
    using Sort = cub::BlockRadixSort<unsigned, 128, 8, int>;
    __shared__ typename Sort::TempStorage storage;
    int row = blockIdx.y;
    int tile = blockIdx.x;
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
}
select_tile<<<dim3(out0_shape1 / SMALL_K, out0_shape0), 128>>>(@ARGS);
"""

_TILE_GEN = """
__global__ static void select_tile_gen(@ARGS_DEF) {
    @PRECALC
    using Sort = cub::BlockRadixSort<unsigned, 128, 8, int>;
    __shared__ typename Sort::TempStorage storage;
    int row = blockIdx.x;
    int tile = blockIdx.y;
    unsigned keys[8];
    int ids[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int64_t col = int64_t(tile) * 1024 + threadIdx.x * 8 + j;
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
}
select_tile_gen<<<dim3(out0_shape0, out0_shape1 / SMALL_K), 128>>>(@ARGS);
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


def wide_topk_cuda(x, k, dim=-1, largest=True, sorted=True):
    """Block-radix top-k selection on CUDA: 1-pass for <=1024 cols, tiled for wider rows."""
    import jittor as jt
    from jittor._core.dtypes import dtype_name

    first_radix_bit = _FIRST_RADIX_BIT[dtype_name(x.dtype)]
    orig_shape = tuple(int(s) for s in x.shape)
    ndim = len(orig_shape)
    cols = orig_shape[-1]
    rows = prod(orig_shape[:-1]) if ndim > 1 else 1

    # Preserve exact legacy wide-2D path for wide vocab top-k.
    if ndim == 2 and largest and sorted and k <= 32 and rows <= 65535 and cols >= 20000:
        ids = None
        cur_cols = cols
        while True:
            tiles = (cur_cols + 1023) // 1024
            inputs = [x] if ids is None else [x, ids]
            fetch = 'int(col)' if ids is None else '@in1(row,col)'
            source = (_TILE.replace('COLUMNS', str(cur_cols)).replace('FETCH_ID', fetch)
                           .replace('SMALL_K', str(k))
                           .replace('FIRST_RADIX_BIT', str(first_radix_bit)))
            ids = jt.code((rows, tiles * k), jt.int32, inputs, cuda_header=_HEADER, cuda_src=source)
            if tiles == 1:
                break
            cur_cols = tiles * k
        if first_radix_bit:
            return tuple(jt.code([(rows, k)] * 2, [x.dtype, jt.int64], [x, ids],
                                 cuda_src=_GATHER_STABLE))
        return tuple(jt.code([(rows, k)] * 2, [x.dtype, jt.int64], [x, ids],
                             cuda_header=_HEADER, cuda_src=_ORDER.replace('K', str(k))))

    x2d = x.contiguous().reshape(rows, cols) if (ndim != 2 or not x._storage_is_contiguous()) else x
    sort_method = "SortDescending" if largest else "Sort"
    order_fn = "order_key_desc" if largest else "order_key_asc"
    pad_key = "0u" if largest else "0xffff0000u"

    ids = None
    cur_cols = cols
    while cur_cols > 1024:
        tiles = (cur_cols + 1023) // 1024
        inputs = [x2d] if ids is None else [x2d, ids]
        fetch = "int(col)" if ids is None else "@in1(row, col)"
        source = (
            _TILE_GEN
            .replace("COLUMNS", str(cur_cols))
            .replace("FETCH_ID", fetch)
            .replace("SMALL_K", str(k))
            .replace("FIRST_RADIX_BIT", str(first_radix_bit))
            .replace("SORT_METHOD", sort_method)
            .replace("ORDER_KEY", order_fn)
            .replace("PAD_KEY", pad_key)
        )
        ids = jt.code((rows, tiles * k), jt.int32, inputs, cuda_header=_HEADER, cuda_src=source)
        cur_cols = tiles * k

    if cur_cols <= 256:
        b_threads, b_items = 64, 4
    elif cur_cols <= 512:
        b_threads, b_items = 128, 4
    else:
        b_threads, b_items = 128, 8

    inputs = [x2d] if ids is None else [x2d, ids]
    fetch = "int(col)" if ids is None else "@in1(row, col)"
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
    vals, out_ids = jt.code(
        [(rows, k), (rows, k)], [x.dtype, jt.int64], inputs,
        cuda_header=_HEADER, cuda_src=source,
    )
    if ndim != 2:
        out_shape = orig_shape[:-1] + (k,)
        vals = vals.reshape(out_shape)
        out_ids = out_ids.reshape(out_shape)
    return vals, out_ids
