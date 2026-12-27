"""CUDA fusion of a short, explicitly staged FP16 attention readout.

Both matrix products accumulate in float32. Store-equivalent casts round the
scores, each bias add, and the softmax probabilities to FP16 before the next
stage. A fresh sequence-major output replaces the requested contiguous copy.
"""

from functools import lru_cache

import jittor as jt
import math as _math
from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import backend_op

_BACKEND_SDPA = backend_op("sdpa")


def _offset_expression(layout, row, column):
    shape, strides, offset = layout
    terms = [f"{offset}LL"]
    span = 1
    for extent, stride in reversed(tuple(zip(shape[:-2], strides[:-2]))):
        if extent > 1 and stride:
            terms.append(f"(prefix / {span} % {extent}) * {stride}LL")
        span *= extent
    if strides[-2]:
        terms.append(f"({row}) * {strides[-2]}LL")
    if strides[-1]:
        terms.append(f"({column}) * {strides[-1]}LL")
    return " + ".join(terms)


def _tile_load(layout, name, tile, row_start, rows, tile_rows, width, pitch):
    offset = _offset_expression(layout, "row", "col")
    _, stride, start = layout
    single = f'''
    for (int item = threadIdx.x; item < {tile_rows * pitch}; item += 128) {{
        const int idx = item / {pitch};
        const int row = ({row_start}) + idx, col = item % {pitch};
        {tile}[swizzle(idx, col, {pitch})] = row < {rows} && col < {width} ?
            {name}[{offset}] : __float2half_rn(0.0f);
    }}'''
    if width % 8 or stride[-1] != 1 or start % 8 or any(step % 8 for step in stride[:-1]):
        return single
    return f'''
    if ((reinterpret_cast<uintptr_t>({name}) & 15) == 0) {{
        for (int item = threadIdx.x * 8; item < {tile_rows * pitch}; item += 128 * 8) {{
            const int idx = item / {pitch};
            const int row = ({row_start}) + idx, col = item % {pitch};
            const bool valid = row < {rows} && col < {width};
            copy_tile({tile} + swizzle(idx, col, {pitch}), {name} + (valid ? {offset} : 0), valid);
        }}
    }} else {{
        {single}
    }}'''


@lru_cache(maxsize=256)
def _attention_source(layouts):
    batch, heads, queries, depth = layouts[0][0]
    keys, width = layouts[2][0][-2:]
    padded_keys = 64
    padded_depth = max(16, 1 << (depth - 1).bit_length())
    padded_width = max(16, 1 << (width - 1).bit_length())
    add_count = len(layouts) - 3
    bias_args = ''.join(f', const in{index + 3}_type* bias{index}' for index in range(add_count))
    bias_loads = ''.join(
        f'                score = __hadd(score, bias{index}[{_offset_expression(bias, "row", "col")}]);\n'
        for index, bias in enumerate(layouts[3:]))
    query_load = _tile_load(layouts[0], 'query', 'q_tile', 'first', queries, 16, depth, padded_depth)
    key_load = _tile_load(layouts[1], 'key', 'k_tile', 0, keys, padded_keys, depth, padded_depth)
    value_load = _tile_load(layouts[2], 'value', 'v_tile', 0, keys, padded_keys, width, padded_width)
    launch_args = ''.join(f', in{index + 3}_p' for index in range(add_count))
    return f'''
__device__ __forceinline__ int swizzle(int row, int col, int pitch) {{
    const int shift = pitch == 64 ? 0 : (pitch == 32 ? 1 : 2);
    const int phase = (row >> shift) & (pitch / 8 - 1);
    return row * pitch + (col ^ (phase * 8));
}}
__device__ __forceinline__ void copy_tile(__half* dst, const __half* src, bool valid) {{
    const uint32_t offset = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" : :
        "r"(offset), "l"(src), "r"(valid ? 16 : 0));
}}
__device__ __forceinline__ void load_a(const __half* address, uint32_t (&regs)[4]) {{
    uint32_t shared_address = __cvta_generic_to_shared(address);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0,%1,%2,%3}}, [%4];"
        : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3]) : "r"(shared_address));
}}
__device__ __forceinline__ void load_b(const __half* address, uint32_t (&regs)[2]) {{
    uint32_t shared_address = __cvta_generic_to_shared(address);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%0,%1}}, [%2];"
        : "=r"(regs[0]), "=r"(regs[1]) : "r"(shared_address));
}}
__device__ __forceinline__ void load_b_trans(const __half* address, uint32_t (&regs)[2]) {{
    uint32_t shared_address = __cvta_generic_to_shared(address);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{%0,%1}}, [%2];"
        : "=r"(regs[0]), "=r"(regs[1]) : "r"(shared_address));
}}
__device__ __forceinline__ void mma_tile(const uint32_t (&lhs)[4], const uint32_t (&rhs)[2],
                                         float (&accum)[4]) {{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};"
        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
        : "r"(lhs[0]), "r"(lhs[1]), "r"(lhs[2]), "r"(lhs[3]), "r"(rhs[0]), "r"(rhs[1]));
}}
__global__ void short_attention(const in0_type* query, const in1_type* key,
                                const in2_type* value, out0_type* output{bias_args}) {{
    constexpr int QUERIES = {queries}, HEADS = {heads}, KEYS = {keys}, WIDTH = {width};
    constexpr int DEPTH_PAD = {padded_depth}, KEY_PAD = {padded_keys}, WIDTH_PAD = {padded_width};
    const int prefix = blockIdx.y;
    const int first = blockIdx.x * 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row_group = lane >> 2, pair_col = (lane & 3) * 2;
    __shared__ __align__(32) __half q_tile[16 * DEPTH_PAD];
    __shared__ __align__(32) __half k_tile[KEY_PAD * DEPTH_PAD];
    __shared__ __align__(32) __half v_tile[KEY_PAD * WIDTH_PAD];
    __shared__ __align__(32) __half p_tile[16 * KEY_PAD];
    __shared__ float maxima[16][4], sums[16][4];
    {query_load}
    {key_load}
    {value_load}
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float scores[2][4] = {{}};
    #pragma unroll
    for (int inner = 0; inner < DEPTH_PAD; inner += 16) {{
        uint32_t packed_q[4];
        load_a(q_tile + swizzle(lane & 15, inner + (lane >> 4) * 8, DEPTH_PAD), packed_q);
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {{
            uint32_t packed_k[2];
            load_b(k_tile + swizzle(warp * 16 + tile * 8 + (lane & 7),
                   inner + ((lane >> 3) & 1) * 8, DEPTH_PAD), packed_k);
            mma_tile(packed_q, packed_k, scores[tile]);
        }}
    }}
    float local_max[2] = {{-INFINITY, -INFINITY}};
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {{
        #pragma unroll
        for (int tag = 0; tag < 4; ++tag) {{
            const int row = first + row_group + (tag >> 1) * 8;
            const int col = warp * 16 + tile * 8 + pair_col + (tag & 1);
            float updated = -INFINITY;
            if (row < QUERIES && col < KEYS) {{
                __half score = __float2half_rn(scores[tile][tag]);
                {bias_loads}
                updated = __half2float(score);
            }}
            scores[tile][tag] = updated;
            local_max[tag >> 1] = fmaxf(local_max[tag >> 1], updated);
        }}
    }}
    #pragma unroll
    for (int half = 0; half < 2; ++half) {{
        float high = local_max[half];
        high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, 1));
        high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, 2));
        if (!pair_col) maxima[row_group + half * 8][warp] = high;
    }}
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {{
        const float* highs = maxima[row_group + half * 8];
        local_max[half] = fmaxf(fmaxf(highs[0], highs[1]), fmaxf(highs[2], highs[3]));
    }}
    float local_sum[2] = {{}};
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {{
        #pragma unroll
        for (int tag = 0; tag < 4; ++tag) {{
            const int row = first + row_group + (tag >> 1) * 8;
            const int col = warp * 16 + tile * 8 + pair_col + (tag & 1);
            float exponential = row < QUERIES && col < KEYS ?
                expf(scores[tile][tag] - local_max[tag >> 1]) : 0.0f;
            scores[tile][tag] = exponential;
            local_sum[tag >> 1] += exponential;
        }}
    }}
    #pragma unroll
    for (int half = 0; half < 2; ++half) {{
        float total = local_sum[half];
        total += __shfl_xor_sync(0xffffffff, total, 1);
        total += __shfl_xor_sync(0xffffffff, total, 2);
        if (!pair_col) sums[row_group + half * 8][warp] = total;
    }}
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {{
        const float* totals = sums[row_group + half * 8];
        local_sum[half] = 1.0f / ((totals[0] + totals[1]) + (totals[2] + totals[3]));
    }}
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {{
        #pragma unroll
        for (int tag = 0; tag < 4; ++tag) {{
            const int row = row_group + (tag >> 1) * 8;
            const int col = warp * 16 + tile * 8 + pair_col + (tag & 1);
            p_tile[swizzle(row, col, KEY_PAD)] = first + row < QUERIES && col < KEYS ?
                __float2half_rn(scores[tile][tag] * local_sum[tag >> 1]) : __float2half_rn(0.0f);
        }}
    }}
    __syncthreads();
    #pragma unroll
    for (int tile = 0; tile < (WIDTH + 31) / 32; ++tile) {{
        const int out_group = tile * 32 + warp * 8;
        if (out_group >= WIDTH) continue;
        float out_pack[4] = {{}};
        #pragma unroll
        for (int inner = 0; inner < KEYS; inner += 16) {{
            uint32_t packed_p[4], packed_v[2];
            load_a(p_tile + swizzle(lane & 15, inner + (lane >> 4) * 8, KEY_PAD), packed_p);
            load_b_trans(v_tile + swizzle(inner + (lane & 15), out_group, WIDTH_PAD), packed_v);
            mma_tile(packed_p, packed_v, out_pack);
        }}
        #pragma unroll
        for (int tag = 0; tag < 4; ++tag) {{
            const int row = first + row_group + (tag >> 1) * 8;
            const int col = out_group + pair_col + (tag & 1);
            if (row < QUERIES && col < WIDTH)
                output[((prefix / HEADS * QUERIES + row) * HEADS + prefix % HEADS) * WIDTH + col]
                    = __float2half_rn(out_pack[tag]);
        }}
    }}
}}
short_attention<<<dim3({(queries+15)//16}, {batch*heads}), 128>>>(in0_p, in1_p, in2_p, out0_p{launch_args});
CHECK(0 == cudaGetLastError());
'''


def _fp16_cuda(tensor):
    return tensor.placement_backend == 1 and dtype_name(tensor.dtype) == "float16"


def _attention_capture(tensor):
    from jittor._runtime import step_capture

    capture = step_capture._ACTIVE
    if (capture is not None and jt.flags.no_grad
            and not (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)
            and tensor.placement_backend == 1
            and dtype_name(tensor.dtype) in ("float32", "float16", "bfloat16")):
        return capture
    return None


def _capture(tensor):
    from jittor._runtime import step_capture

    capture = step_capture._ACTIVE
    if capture is not None and jt.flags.no_grad and _fp16_cuda(tensor):
        architectures = jt.flags.cuda_archs
        if architectures and min(architectures) >= 80:
            return capture
    return None


def _stamp(tensor):
    return tensor, tensor.var_ptr, tensor._saved_storage_version()


def _unchanged(stamp):
    tensor, pointer, version = stamp
    return tensor.var_ptr == pointer and tensor._saved_storage_version() == version


def record_matmul(result, lhs, rhs):
    capture = _capture(result)
    if (capture is not None and result._producer_name() == "cublas_batched_matmul"
            and _fp16_cuda(lhs) and _fp16_cuda(rhs)
            and lhs.ndim == 4 and rhs.ndim == 4
            and lhs.shape[:2] == rhs.shape[:2] and lhs.shape[0] * lhs.shape[1] <= 65535
            and all(16 <= dim <= 64 for dim in (*lhs.shape[-2:], rhs.shape[-1]))):
        capture.short_attention[result.var_ptr] = ("matmul", _stamp(result), (_stamp(lhs), _stamp(rhs)))
        return
    ac = _attention_capture(result)
    if (ac is not None and result._producer_name() in ("cublas_batched_matmul", "code")
            and result.ndim in (3, 4) and lhs.ndim == result.ndim and rhs.ndim == result.ndim
            and lhs.dtype == result.dtype and rhs.dtype == result.dtype
            and lhs.shape[:-2] == rhs.shape[:-2]):
        lq, d = int(lhs.shape[-2]), int(lhs.shape[-1])
        lk = int(rhs.shape[-1])
        if 0 < d <= 128 and max(lq, lk) >= 128 and lq * lk >= 16384:
            ac.short_attention[result.var_ptr] = (
                "score_matmul", _stamp(result), (_stamp(lhs), _stamp(rhs)))


def record_softmax(result, scores):
    capture = _capture(result)
    if (capture is not None and capture.short_attention and result.ndim == 4
            and 16 <= int(result.shape[-1]) <= 64):
        capture.short_attention[result.var_ptr] = ("softmax", _stamp(result), (_stamp(scores),))
        return
    ac = _attention_capture(result)
    if (ac is not None and ac.short_attention and result.ndim in (3, 4)
            and int(result.shape[-1]) >= 128):
        ac.short_attention[result.var_ptr] = (
            "attn_softmax", _stamp(result), (_stamp(scores),))


def _source(capture, value, op):
    entry = capture.short_attention.get(value.var_ptr)
    if (entry is None or entry[0] != op or value.is_finished
            or not _unchanged(entry[1]) or not all(_unchanged(stamp) for stamp in entry[2])
            or len(value._inputs()) != len(entry[2])):
        return None
    return tuple(stamp[0] for stamp in entry[2])


def _score_operands(capture, scores):
    additions = []
    for _ in range(10):
        pair = _source(capture, scores, "matmul")
        if pair is not None:
            return pair, tuple(reversed(additions))
        op = scores._producer_op()
        if op in ("clone", "reshape") and scores._storage_is_contiguous():
            inputs = scores._inputs()
            if len(inputs) != 1:
                return None
            parent = inputs[0]
            if not parent._storage_is_contiguous() or parent.numel() != scores.numel():
                return None
            scores = parent
        elif op == "binary.add" and len(additions) < 2:
            inputs = scores._inputs()
            if len(inputs) != 2:
                return None
            lhs, rhs = inputs
            if (lhs.shape != rhs.shape or rhs.shape != scores.shape
                    or not _fp16_cuda(lhs) or not _fp16_cuda(rhs)):
                return None
            additions.append(rhs)
            scores = lhs
        else:
            return None
    return None


def _dense_root(value):
    strides = tuple(value._storage_strides())
    if not value.numel() or any(stride < 0 for stride in strides):
        return None
    root = value
    for _ in range(12):
        if root._storage_is_contiguous():
            break
        if root.is_finished or not root._producer_is_view():
            return None
        inputs = root._inputs()
        if len(inputs) != 1:
            return None
        root = inputs[0]
    else:
        return None
    shape = tuple(value.shape)
    extent = sum((length - 1) * stride for length, stride in zip(shape, strides))
    offset = value._storage_offset() - root._storage_offset()
    if (root.dtype != value.dtype or root.placement_backend != value.placement_backend
            or root.device_id != value.device_id or offset < 0 or offset + extent >= root.numel()):
        return None
    return root, (shape, strides, offset)


def try_contiguous(value):
    """Read the softmax product's sequence-major copy directly from its operands."""
    capture = _capture(value)
    if capture is None or not capture.short_attention or value.ndim != 4:
        return None
    product = value
    for _ in range(4):
        if product.is_finished or not product._producer_is_view():
            return None
        inputs = product._inputs()
        if len(inputs) != 1:
            return None
        product = inputs[0]
        operands = _source(capture, product, "matmul")
        if operands is not None:
            break
    else:
        return None
    if product.ndim != 4:
        return None
    permutation = (0, 2, 1, 3)
    product_strides = product._storage_strides()
    if (tuple(value.shape) != tuple(product.shape[axis] for axis in permutation)
            or tuple(value._storage_strides()) != tuple(product_strides[axis] for axis in permutation)
            or value._storage_offset() != product._storage_offset()):
        return None
    probabilities, values = operands
    softmax_inputs = _source(capture, probabilities, "softmax")
    if softmax_inputs is None:
        return None
    matched_scores = _score_operands(capture, softmax_inputs[0])
    if matched_scores is None:
        return None
    (query, key), additions = matched_scores
    if (query.shape[:2] != values.shape[:2] or key.shape[:2] != values.shape[:2]
            or query.shape[-2] != probabilities.shape[-2] or key.shape[-1] != probabilities.shape[-1]
            or query.shape[-1] != key.shape[-2] or values.shape[-2] != probabilities.shape[-1]
            or any(addition.shape[-2:] != probabilities.shape[-2:]
                   or addition.numel() != probabilities.numel() for addition in additions)):
        return None
    key_rows = key._storage_permute(jt.NanoVector((0, 1, 3, 2)))
    descriptors = [_dense_root(tensor) for tensor in (query, key_rows, values, *additions)]
    if any(descriptor is None for descriptor in descriptors):
        return None
    roots, layouts = zip(*descriptors)
    cuda_src = _attention_source(layouts)
    return jt.code(value.shape, value.dtype, roots, cuda_src=cuda_src,
                   cuda_header='#include <cuda_fp16.h>\n#include <type/fp16_compute.h>')


def _scalar_constant(value):
    """Read a positive finite scalar constant without forcing GPU execution."""
    cur = value
    for _ in range(4):
        if cur._producer_op() == "broadcast_to":
            ins = cur._inputs()
            if len(ins) != 1:
                return None
            cur = ins[0]
            continue
        break
    if cur.numel() != 1 or cur._producer_name() != "array":
        return None
    try:
        scalar = float(cur.item())
    except (TypeError, ValueError, RuntimeError):
        return None
    if not (scalar > 0.0 and scalar < float("inf")):
        return None
    return scalar


def _unwrap_broadcast_mask(mask):
    if mask._producer_op() == "broadcast_to":
        ins = mask._inputs()
        if len(ins) == 1 and ins[0].placement_backend == 1:
            return ins[0]
    return mask


def _trace_score_matmul(capture, node, target_dtype, lq, lk, depth=0):
    """Walk backwards from softmax input to a recorded ``score_matmul``."""
    if depth > 12 or node.is_finished:
        return None
    pair = _source(capture, node, "score_matmul")
    if pair is not None:
        return pair, 1.0, (), None
    op = node._producer_op()
    if op == "cast":
        ins = node._inputs()
        if (len(ins) == 1 and dtype_name(node.dtype) == "float32"
                and dtype_name(ins[0].dtype) == target_dtype):
            return _trace_score_matmul(capture, ins[0], target_dtype, lq, lk, depth + 1)
        return None
    if op in ("clone", "reshape") and node._storage_is_contiguous():
        ins = node._inputs()
        if (len(ins) == 1 and ins[0]._storage_is_contiguous() and ins[0].numel() == node.numel()
                and (op != "reshape" or (ins[0].ndim >= 1 and node.ndim >= 1
                                         and int(ins[0].shape[-1]) == lk and int(node.shape[-1]) == lk))):
            found = _trace_score_matmul(capture, ins[0], target_dtype, lq, lk, depth + 1)
            if found is None:
                return None
            pair, scale, masks, bh_4d = found
            if bh_4d is None and node.ndim == 4 and tuple(int(s) for s in node.shape[-2:]) == (lq, lk):
                bh_4d = (int(node.shape[0]), int(node.shape[1]))
            return pair, scale, masks, bh_4d
        return None
    if op in ("binary.multiply", "binary.divide"):
        ins = node._inputs()
        if len(ins) != 2:
            return None
        lhs, rhs = ins
        scalar = _scalar_constant(rhs)
        src = lhs
        if scalar is None and op == "binary.multiply":
            scalar = _scalar_constant(lhs)
            src = rhs
        if scalar is None:
            return None
        found = _trace_score_matmul(capture, src, target_dtype, lq, lk, depth + 1)
        if found is None:
            return None
        pair, inner_scale, masks, bh_4d = found
        if masks:
            return None
        factor = scalar if op == "binary.multiply" else (1.0 / scalar)
        return pair, inner_scale * factor, masks, bh_4d
    if op == "binary.add":
        ins = node._inputs()
        if len(ins) != 2:
            return None
        lhs, rhs = ins
        for src, other in ((lhs, rhs), (rhs, lhs)):
            found = _trace_score_matmul(capture, src, target_dtype, lq, lk, depth + 1)
            if found is None:
                continue
            pair, scale, masks, bh_4d = found
            if len(masks) >= 2:
                return None
            mask = _unwrap_broadcast_mask(other)
            if mask.placement_backend != 1:
                return None
            if bh_4d is None and node.ndim == 4 and tuple(int(s) for s in node.shape[-2:]) == (lq, lk):
                bh_4d = (int(node.shape[0]), int(node.shape[1]))
            return pair, scale, (*masks, mask), bh_4d
    return None


def _normalize_mask_4d(masks, b, h, lq, lk, target_dtype):
    if not masks:
        return None
    mask = masks[0] if len(masks) == 1 else (masks[0] + masks[1])
    if dtype_name(mask.dtype) != target_dtype:
        if target_dtype == "float32" and dtype_name(mask.dtype) in ("float16", "bfloat16"):
            mask = mask.cast("float32")
        else:
            return False
    shape = tuple(int(s) for s in mask.shape)
    if len(shape) == 3 and shape == (b * h, lq, lk):
        mask = mask.reshape((b, h, lq, lk))
        shape = (b, h, lq, lk)
    if len(shape) != 4:
        return False
    target = (b, h, lq, lk)
    if any(dim not in (1, t) for dim, t in zip(shape, target)):
        return False
    return mask


def try_fused_attention_matmul(probs, value):
    """Fuse eager ``matmul(softmax(matmul(Q, K^T) [+ mask]), V)`` during capture."""
    if probs.ndim not in (3, 4) or value.ndim != probs.ndim:
        return None
    if probs.dtype != value.dtype or probs.shape[:-2] != value.shape[:-2]:
        return None
    capture = _attention_capture(probs)
    if capture is None or not capture.short_attention:
        return None
    lq, lk = int(probs.shape[-2]), int(probs.shape[-1])
    d = int(value.shape[-1])
    if int(value.shape[-2]) != lk or not 0 < d <= 128 or max(lq, lk) < 128 or lq * lk < 16384:
        return None
    target_dtype = dtype_name(value.dtype)
    cur = probs
    softmax_inputs = None
    for _ in range(4):
        if cur.is_finished:
            return None
        softmax_inputs = _source(capture, cur, "attn_softmax")
        if softmax_inputs is not None:
            break
        op = cur._producer_op()
        ins = cur._inputs()
        if (op == "cast" and len(ins) == 1
                and target_dtype in ("float16", "bfloat16")
                and dtype_name(ins[0].dtype) == "float32"):
            cur = ins[0]
            continue
        if (op in ("clone", "reshape") and len(ins) == 1
                and cur._storage_is_contiguous() and ins[0]._storage_is_contiguous()
                and ins[0].numel() == cur.numel()
                and (op != "reshape" or (ins[0].ndim >= 1 and cur.ndim >= 1
                                         and int(ins[0].shape[-1]) == lk and int(cur.shape[-1]) == lk))):
            cur = ins[0]
            continue
        return None
    if softmax_inputs is None:
        return None
    traced = _trace_score_matmul(capture, softmax_inputs[0], target_dtype, lq, lk)
    if traced is None:
        return None
    (query, key_t), scale, masks, bh_4d = traced
    if (query.dtype != value.dtype or key_t.dtype != value.dtype
            or query.ndim != probs.ndim or key_t.ndim != probs.ndim
            or query.shape[:-2] != probs.shape[:-2] or key_t.shape[:-2] != probs.shape[:-2]
            or int(query.shape[-2]) != lq or int(query.shape[-1]) != d
            or int(key_t.shape[-2]) != d or int(key_t.shape[-1]) != lk):
        return None
    from jittor.nn.functional.matrix import _transpose_base_last2
    key_base = _transpose_base_last2(key_t)
    if key_base is not None:
        key = key_base
    else:
        axes = tuple(range(key_t.ndim - 2)) + (key_t.ndim - 1, key_t.ndim - 2)
        key = key_t.transpose(axes)
    if probs.ndim == 4:
        b, h = int(probs.shape[0]), int(probs.shape[1])
        q4, k4, v4 = query, key, value
    else:
        bh = int(probs.shape[0])
        if bh_4d is not None and bh_4d[0] * bh_4d[1] == bh:
            b, h = bh_4d
        else:
            b, h = 1, bh
        q4 = query.reshape((b, h, lq, d))
        k4 = key.reshape((b, h, lk, d))
        v4 = value.reshape((b, h, lk, d))
    mask4 = _normalize_mask_4d(masks, b, h, lq, lk, target_dtype)
    if mask4 is False:
        return None
    if target_dtype == "float32":
        from .fused_attention_f32_cuda import _fused_attention_f32
        out4 = _fused_attention_f32(
            q4, k4, v4, attn_mask=mask4, dropout_p=0.0, is_causal=False, scale=scale)
    else:
        from jittor._runtime.dispatch import try_dispatch
        out4 = try_dispatch(
            "nn.fused_attention", q4, k4, v4, attn_mask=mask4,
            dropout_p=0.0, is_causal=False, scale=scale)
    if out4 is None:
        return None
    return out4.reshape((int(probs.shape[0]), lq, d)) if probs.ndim == 3 else out4


# ---------------------------------------------------------------------------
# High-throughput inference FlashAttention kernels (D=64):
# 1. FP32 register-tiled FlashAttention (BM=64, BN=32, 16x8 subwarp, shuffle PV)
#    + FP32 Split-KV for low-query / long-key cross-attention (Lq<=32, Lk>=256).
# 2. FP16 TensorCore mma.sync.aligned.m16n8k16 FlashAttention-2 (BM=64, BN=64,
#    overflow-guarded mma.f16 with per-tile exact mma.f32 fallback).
# Both consume zero-copy strided QKV views (e.g. PackedLinears [B,S,3,H,D]).
# ---------------------------------------------------------------------------

def _same_cuda_placement(a, b):
    pa, pb = int(a.placement_backend), int(b.placement_backend)
    if pa == pb:
        return True
    return bool(jt.flags.use_cuda) and pa in (-1, 1) and pb in (-1, 1)


def _dense_storage_layout_4d(tensor, allow_view_inputs=False, walk_to_root=False):
    """Return ``(dense_root, strides_4d, offset)`` if ``tensor`` is a 4D view
    with contiguous last dim over a dense CUDA buffer, else None."""
    if not isinstance(tensor, jt.Var) or tensor.ndim != 4:
        return None
    strides = tuple(int(s) for s in tensor._storage_strides())
    if any(int(n) <= 0 for n in tensor.shape) or strides[-1] != 1 or any(s < 0 for s in strides):
        return None
    root = tensor
    seen = set()
    while walk_to_root or not root._storage_is_contiguous():
        rvp = int(root.var_ptr)
        if rvp in seen:
            if walk_to_root and root._storage_is_contiguous():
                break
            return None
        seen.add(rvp)
        parent = root._view_base_object()
        if not isinstance(parent, jt.Var):
            if not allow_view_inputs or root.is_finished or not root._producer_is_view():
                if walk_to_root and root._storage_is_contiguous():
                    break
                return None
            ins = root._inputs()
            if not ins:
                if walk_to_root and root._storage_is_contiguous():
                    break
                return None
            parent = ins[0]
        if not isinstance(parent, jt.Var) or parent.var_ptr == root.var_ptr:
            if walk_to_root and root._storage_is_contiguous():
                break
            return None
        if (dtype_name(parent.dtype) != dtype_name(tensor.dtype)
                or not _same_cuda_placement(parent, tensor)):
            if walk_to_root and root._storage_is_contiguous():
                break
            return None
        if parent.device_id >= 0 and tensor.device_id >= 0 and parent.device_id != tensor.device_id:
            if walk_to_root and root._storage_is_contiguous():
                break
            return None
        root = parent
    if (dtype_name(root.dtype) != dtype_name(tensor.dtype)
            or not _same_cuda_placement(root, tensor)):
        return None
    if root.device_id >= 0 and tensor.device_id >= 0 and root.device_id != tensor.device_id:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + sum((int(n) - 1) * s for n, s in zip(tensor.shape, strides))
    if offset < 0 or end >= int(root.numel()):
        return None
    return (root.detach() if root.requires_grad else root), strides, offset


def _unwrap_dense_storage_layout_4d(tensor):
    """Like ``_dense_storage_layout_4d`` but also unwraps a pending contiguous
    copy over a 4D transpose/strided view (e.g. HuggingFace ``.transpose(1, 2).contiguous()``)
    so inference attention reads the dense backing projection directly without
    launching an intermediate copy kernel."""
    if isinstance(tensor, jt.Var) and tensor.ndim == 4 and not tensor.is_finished and tensor._is_pending_contiguous():
        ins = tensor._inputs()
        view = ins[0] if ins else None
        while isinstance(view, jt.Var) and not view.is_finished and view._producer_name() == "clone":
            vins = view._inputs()
            view = vins[0] if vins else None
        if isinstance(view, jt.Var) and view.ndim == 4:
            lay = _dense_storage_layout_4d(view)
            if lay is not None:
                return lay
            if not view.is_finished and tuple(view._producer_transpose_axes()) == (0, 2, 1, 3):
                vins = view._inputs()
                src = vins[0] if vins else None
                if (isinstance(src, jt.Var) and src.ndim == 4
                        and src._storage_is_contiguous()
                        and dtype_name(src.dtype) == dtype_name(tensor.dtype)
                        and int(src.placement_backend) == int(tensor.placement_backend)):
                    st = tuple(int(s) for s in src._storage_strides())
                    if st[-1] == 1 and all(s >= 0 for s in st):
                        return (src.detach() if src.requires_grad else src), (st[0], st[2], st[1], st[3]), 0
    return _dense_storage_layout_4d(tensor)


def _strip_clone_vars(v):
    while isinstance(v, jt.Var) and not v.is_finished and v._producer_name() == "clone":
        ins = v._inputs()
        if not ins:
            break
        v = ins[0]
    return v


def _peel_prefix_interleaved_rope_4d(tensor):
    """Peel a pending ``cat([prefix, x * cos + rot(x) * sin], dim=2)`` or
    ``x * cos + rot(x) * sin`` expression for 4D ``float16`` Q/K tensors.

    Returns ``(base_layout, npt, cos_layout, sin_layout, cs_dtype)`` or ``None``,
    where ``base_layout`` is ``(root, strides_4d, offset)`` covering all ``L``
    tokens ``[0, L)``, tokens ``[0, npt)`` pass through unrotated, and tokens
    ``[npt, L)`` apply interleaved adjacent-pair RoPE using ``cos_layout`` and
    ``sin_layout`` indexed at ``token - npt``.
    """
    if not isinstance(tensor, jt.Var) or tensor.ndim != 4 or tensor.is_finished:
        return None
    if dtype_name(tensor.dtype) != "float16":
        return None
    b, h, l_tot, d = (int(s) for s in tensor.shape)
    if d != 64 or l_tot <= 0:
        return None

    cur = _strip_clone_vars(tensor)
    npt = 0
    prefix_lay = None
    prod = cur._producer_name()
    if prod in ("fast_cat2", "concat", "mapped_concat"):
        ins = cur._inputs()
        if len(ins) != 2:
            return None
        prefix, body_rot = ins[0], ins[1]
        if (not isinstance(prefix, jt.Var) or not isinstance(body_rot, jt.Var)
                or prefix.ndim != 4 or body_rot.ndim != 4
                or dtype_name(prefix.dtype) != "float16"):
            return None
        ps = tuple(int(s) for s in prefix.shape)
        bs = tuple(int(s) for s in body_rot.shape)
        if (ps[0] != b or ps[1] != h or ps[3] != d
                or bs[0] != b or bs[1] != h or bs[3] != d
                or ps[2] <= 0 or bs[2] <= 0 or ps[2] + bs[2] != l_tot):
            return None
        prefix_lay = _dense_storage_layout_4d(prefix, allow_view_inputs=True, walk_to_root=True)
        if prefix_lay is None:
            return None
        npt = ps[2]
        cur = _strip_clone_vars(body_rot)

    if cur.is_finished:
        return None
    # Unwrap optional cast from float32 -> float16 (e.g. `.type_as(v)`).
    if cur._producer_unary() == "float16":
        c_ins = cur._inputs()
        if not c_ins:
            return None
        cur = _strip_clone_vars(c_ins[0])
    if cur.is_finished or cur._producer_op() != "binary.add":
        return None
    add_ins = cur._inputs()
    if len(add_ins) != 2:
        return None

    from jittor.compat.torch.installers.tensor.interleaved_rope import is_interleaved_rotate_of

    rot_len = l_tot - npt
    for cos_term, sin_term in (add_ins, (add_ins[1], add_ins[0])):
        cos_term = _strip_clone_vars(cos_term)
        sin_term = _strip_clone_vars(sin_term)
        if (cos_term.is_finished or sin_term.is_finished
                or cos_term._producer_op() != "binary.multiply"
                or sin_term._producer_op() != "binary.multiply"):
            continue
        c_ops = cos_term._inputs()
        s_ops = sin_term._inputs()
        if len(c_ops) != 2 or len(s_ops) != 2:
            continue
        for body_cand, cos_cand in (c_ops, (c_ops[1], c_ops[0])):
            body_var = _strip_clone_vars(body_cand)
            if not body_var.is_finished and body_var._producer_unary() == "float32":
                b_ins = body_var._inputs()
                if b_ins:
                    body_var = _strip_clone_vars(b_ins[0])
            if (dtype_name(body_var.dtype) != "float16"
                    or tuple(int(s) for s in body_var.shape) != (b, h, rot_len, d)):
                continue
            body_lay = _dense_storage_layout_4d(body_var, allow_view_inputs=True, walk_to_root=True)
            if body_lay is None:
                continue
            if npt > 0:
                p_root, p_st, p_off = prefix_lay
                b_root, b_st, b_off = body_lay
                if (b_root.var_ptr != p_root.var_ptr
                        or any(ps[i] > 1 and p_st[i] != b_st[i] for i in range(4))
                        or b_off != p_off + npt * b_st[2]):
                    continue
                end_tot = p_off + (b - 1) * b_st[0] + (h - 1) * b_st[1] + (l_tot - 1) * b_st[2] + (d - 1)
                if p_off < 0 or end_tot >= int(b_root.numel()):
                    continue
                base_lay = (b_root, b_st, p_off)
            else:
                base_lay = body_lay

            for rot_cand, sin_cand in (s_ops, (s_ops[1], s_ops[0])):
                rot_var = _strip_clone_vars(rot_cand)
                if not rot_var.is_finished and rot_var._producer_unary() == "float32":
                    r_ins = rot_var._inputs()
                    if r_ins:
                        rot_var = _strip_clone_vars(r_ins[0])
                if not is_interleaved_rotate_of(rot_var, body_var):
                    continue
                cos_v = _strip_clone_vars(cos_cand)
                sin_v = _strip_clone_vars(sin_cand)
                cs_dt = dtype_name(cos_v.dtype)
                if cs_dt not in ("float16", "float32") or dtype_name(sin_v.dtype) != cs_dt:
                    continue
                if (tuple(int(s) for s in cos_v.shape) != (b, h, rot_len, d)
                        or tuple(int(s) for s in sin_v.shape) != (b, h, rot_len, d)):
                    continue
                cos_lay = _dense_storage_layout_4d(cos_v, allow_view_inputs=True)
                sin_lay = _dense_storage_layout_4d(sin_v, allow_view_inputs=True)
                if cos_lay is None or sin_lay is None:
                    continue
                return base_lay, npt, cos_lay, sin_lay, cs_dt
    return None


def _cuda_min_arch():
    archs = tuple(int(a) for a in getattr(jt.flags, "cuda_archs", ()) or ())
    return min(archs) if archs else 0


@lru_cache(maxsize=64)
def _fp32_tiled_header(mask_kind, is_causal, seq_major_out, aligned_qkv=True):
    # mask_kind: 0 = none, 1 = bool, 2 = float32 additive
    mask_param = ""
    if mask_kind == 1:
        mask_param = ", const bool* __restrict__ mask, int msb, int msh, int msq, int msk"
    elif mask_kind == 2:
        mask_param = ", const float* __restrict__ mask, int msb, int msh, int msq, int msk"
    mask_apply = ""
    if mask_kind == 1:
        mask_apply = """
            if (qr < Lq) {
                const int mbase = b * msb + h * msh + qr * msq;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kc = k0 + tx * 4 + c;
                    if (kc < Lk && !mask[mbase + kc * msk]) s[r][c] = -INFINITY;
                }
            }"""
    elif mask_kind == 2:
        mask_apply = """
            if (qr < Lq) {
                const int mbase = b * msb + h * msh + qr * msq;
                const int kc0 = k0 + tx * 4;
                if (msk == 1 && kc0 + 4 <= Lk && ((reinterpret_cast<uintptr_t>(mask + mbase + kc0) & 15u) == 0)) {
                    float4 mv = *reinterpret_cast<const float4*>(mask + mbase + kc0);
                    s[r][0] = (mv.x == -INFINITY) ? -INFINITY : (s[r][0] + mv.x);
                    s[r][1] = (mv.y == -INFINITY) ? -INFINITY : (s[r][1] + mv.y);
                    s[r][2] = (mv.z == -INFINITY) ? -INFINITY : (s[r][2] + mv.z);
                    s[r][3] = (mv.w == -INFINITY) ? -INFINITY : (s[r][3] + mv.w);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int kc = kc0 + c;
                        if (kc < Lk) {
                            float mv = mask[mbase + kc * msk];
                            s[r][c] = (mv == -INFINITY) ? -INFINITY : (s[r][c] + mv);
                        }
                    }
                }
            }"""
    causal_k_end = "min(Lk, q_block + 64)" if is_causal else "Lk"
    causal_cond = "kc >= Lk || kc > qr" if is_causal else "kc >= Lk"
    out_offset = (
        "((long long)b * Lq + qr) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + qr) * 64LL"
    )
    ld4_body = (
        "return *reinterpret_cast<const float4*>(ptr);"
        if aligned_qkv else
        "if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0) return *reinterpret_cast<const float4*>(ptr);\n"
        "    return make_float4(ptr[0], ptr[1], ptr[2], ptr[3]);"
    )
    return f"""
namespace jittor {{
__device__ __forceinline__ float jt_fa_exp2f(float x) {{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}}
__device__ __forceinline__ float4 jt_fa_ld4_f32(const float* ptr) {{
    {ld4_body}
}}

__global__ __launch_bounds__(128)
static void jt_fp32_tiled_attn_d64(
        const float* __restrict__ Q, int qsb, int qsh, int qss,
        const float* __restrict__ K, int ksb, int ksh, int kss,
        const float* __restrict__ V, int vsb, int vsh, int vss,
        float* __restrict__ O,
        int H, int Lq, int Lk, float scale_log2e{mask_param}) {{
    const int q_block = blockIdx.x * 64;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int tid = threadIdx.x;
    const int ty = tid >> 3;
    const int tx = tid & 7;
    const unsigned submask = 0xffu << (tid & 24);
    const float LOG2E = 1.4426950408889634f;

    const float* qb = Q + b * qsb + h * qsh;
    const float* kb = K + b * ksb + h * ksh;
    const float* vb = V + b * vsb + h * vsh;

    __shared__ float sQ[64][68];
    __shared__ float sK[64][36];
    __shared__ float sV[32][68];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {{
        int idx = tid + i * 128;
        int r = idx >> 4;
        int c4 = (idx & 15) * 4;
        int qr = q_block + r;
        float4 v = (qr < Lq) ? jt_fa_ld4_f32(qb + qr * qss + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
        sQ[r][c4 + 0] = v.x * scale_log2e;
        sQ[r][c4 + 1] = v.y * scale_log2e;
        sQ[r][c4 + 2] = v.z * scale_log2e;
        sQ[r][c4 + 3] = v.w * scale_log2e;
    }}

    float o[4][8];
    float m_max[4], l_sum[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        m_max[r] = -INFINITY;
        l_sum[r] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) o[r][c] = 0.0f;
    }}

    const int k_end = {causal_k_end};
    for (int k0 = 0; k0 < k_end; k0 += 32) {{
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
            int idx = tid + i * 128;
            int kl = idx >> 4;
            int c4 = (idx & 15) * 4;
            int kr = k0 + kl;
            float4 kv = (kr < Lk) ? jt_fa_ld4_f32(kb + kr * kss + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = (kr < Lk) ? jt_fa_ld4_f32(vb + kr * vss + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            sK[c4 + 0][kl] = kv.x; sK[c4 + 1][kl] = kv.y;
            sK[c4 + 2][kl] = kv.z; sK[c4 + 3][kl] = kv.w;
            sV[kl][c4 + 0] = vv.x; sV[kl][c4 + 1] = vv.y;
            sV[kl][c4 + 2] = vv.z; sV[kl][c4 + 3] = vv.w;
        }}
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) s[r][c] = 0.0f;

        #pragma unroll
        for (int d = 0; d < 64; ++d) {{
            float q0 = sQ[ty * 4 + 0][d];
            float q1 = sQ[ty * 4 + 1][d];
            float q2 = sQ[ty * 4 + 2][d];
            float q3 = sQ[ty * 4 + 3][d];
            float4 kv = *reinterpret_cast<const float4*>(&sK[d][tx * 4]);
            s[0][0] = fmaf(q0, kv.x, s[0][0]); s[0][1] = fmaf(q0, kv.y, s[0][1]);
            s[0][2] = fmaf(q0, kv.z, s[0][2]); s[0][3] = fmaf(q0, kv.w, s[0][3]);
            s[1][0] = fmaf(q1, kv.x, s[1][0]); s[1][1] = fmaf(q1, kv.y, s[1][1]);
            s[1][2] = fmaf(q1, kv.z, s[1][2]); s[1][3] = fmaf(q1, kv.w, s[1][3]);
            s[2][0] = fmaf(q2, kv.x, s[2][0]); s[2][1] = fmaf(q2, kv.y, s[2][1]);
            s[2][2] = fmaf(q2, kv.z, s[2][2]); s[2][3] = fmaf(q2, kv.w, s[2][3]);
            s[3][0] = fmaf(q3, kv.x, s[3][0]); s[3][1] = fmaf(q3, kv.y, s[3][1]);
            s[3][2] = fmaf(q3, kv.z, s[3][2]); s[3][3] = fmaf(q3, kv.w, s[3][3]);
        }}

        #pragma unroll
        for (int r = 0; r < 4; ++r) {{
            int qr = q_block + ty * 4 + r;
            {mask_apply}
            #pragma unroll
            for (int c = 0; c < 4; ++c) {{
                int kc = k0 + tx * 4 + c;
                if ({causal_cond}) s[r][c] = -INFINITY;
            }}
        }}

        #pragma unroll
        for (int r = 0; r < 4; ++r) {{
            float rmax = fmaxf(fmaxf(s[r][0], s[r][1]), fmaxf(s[r][2], s[r][3]));
            rmax = fmaxf(rmax, __shfl_xor_sync(submask, rmax, 4, 8));
            rmax = fmaxf(rmax, __shfl_xor_sync(submask, rmax, 2, 8));
            rmax = fmaxf(rmax, __shfl_xor_sync(submask, rmax, 1, 8));
            float new_max = fmaxf(m_max[r], rmax);
            if (new_max > -INFINITY) {{
                float alpha = (m_max[r] > -INFINITY) ? jt_fa_exp2f((m_max[r] - new_max){" * LOG2E" if mask_kind == 2 else ""}) : 0.0f;
                m_max[r] = new_max;
                l_sum[r] *= alpha;
                #pragma unroll
                for (int c = 0; c < 8; ++c) o[r][c] *= alpha;
                float psum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {{
                    float p = jt_fa_exp2f((s[r][c] - new_max){" * LOG2E" if mask_kind == 2 else ""});
                    s[r][c] = p;
                    psum += p;
                }}
                psum += __shfl_xor_sync(submask, psum, 4, 8);
                psum += __shfl_xor_sync(submask, psum, 2, 8);
                psum += __shfl_xor_sync(submask, psum, 1, 8);
                l_sum[r] += psum;
            }} else {{
                s[r][0] = s[r][1] = s[r][2] = s[r][3] = 0.0f;
            }}
        }}

        #pragma unroll
        for (int src = 0; src < 8; ++src) {{
            #pragma unroll
            for (int c = 0; c < 4; ++c) {{
                int kl = src * 4 + c;
                float4 v0 = *reinterpret_cast<const float4*>(&sV[kl][tx * 4]);
                float4 v1 = *reinterpret_cast<const float4*>(&sV[kl][32 + tx * 4]);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {{
                    float p = __shfl_sync(submask, s[r][c], src, 8);
                    o[r][0] = fmaf(p, v0.x, o[r][0]);
                    o[r][1] = fmaf(p, v0.y, o[r][1]);
                    o[r][2] = fmaf(p, v0.z, o[r][2]);
                    o[r][3] = fmaf(p, v0.w, o[r][3]);
                    o[r][4] = fmaf(p, v1.x, o[r][4]);
                    o[r][5] = fmaf(p, v1.y, o[r][5]);
                    o[r][6] = fmaf(p, v1.z, o[r][6]);
                    o[r][7] = fmaf(p, v1.w, o[r][7]);
                }}
            }}
        }}
        __syncthreads();
    }}

    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        int qr = q_block + ty * 4 + r;
        if (qr < Lq) {{
            float inv = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
            long long off = {out_offset};
            *reinterpret_cast<float4*>(O + off + tx * 4) = make_float4(o[r][0]*inv, o[r][1]*inv, o[r][2]*inv, o[r][3]*inv);
            *reinterpret_cast<float4*>(O + off + 32 + tx * 4) = make_float4(o[r][4]*inv, o[r][5]*inv, o[r][6]*inv, o[r][7]*inv);
        }}
    }}
}}
}} // namespace jittor
"""


@lru_cache(maxsize=16)
def _fp32_splitkv_header(warps, seq_major_out):
    q_cap = warps * 4
    threads = warps * 32
    out_offset = (
        "((long long)b * Lq + qr) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + qr) * 64LL"
    )
    return f"""
namespace jittor {{
__device__ __forceinline__ float jt_skv_exp2f(float x) {{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}}
__device__ __forceinline__ float4 jt_skv_ld4_f32(const float* ptr) {{
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0)
        return *reinterpret_cast<const float4*>(ptr);
    return make_float4(ptr[0], ptr[1], ptr[2], ptr[3]);
}}

__global__ __launch_bounds__({threads})
static void jt_fp32_splitkv_partial_d64(
        const float* __restrict__ Q, long long qsb, long long qsh, long long qss,
        const float* __restrict__ K, long long ksb, long long ksh, long long kss,
        const float* __restrict__ V, long long vsb, long long vsh, long long vss,
        float* __restrict__ O_part, float* __restrict__ M_part, float* __restrict__ L_part,
        int H, int Lq, int Lk, int n_splits, float scale_log2e) {{
    const int split = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (Lk + n_splits - 1) / n_splits;
    const int k_start = split * chunk;
    const int k_end = min(Lk, k_start + chunk);

    const float* qb = Q + (long long)b * qsb + (long long)h * qsh;
    const float* kb = K + (long long)b * ksb + (long long)h * ksh;
    const float* vb = V + (long long)b * vsb + (long long)h * vsh;

    __shared__ float sQ[{q_cap}][68];
    __shared__ float sK[64][36];
    __shared__ float sV[32][68];

    for (int idx = tid; idx < {q_cap} * 16; idx += {threads}) {{
        int r = idx >> 4;
        int c4 = (idx & 15) * 4;
        float4 v = (r < Lq) ? jt_skv_ld4_f32(qb + (long long)r * qss + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
        sQ[r][c4 + 0] = v.x * scale_log2e;
        sQ[r][c4 + 1] = v.y * scale_log2e;
        sQ[r][c4 + 2] = v.z * scale_log2e;
        sQ[r][c4 + 3] = v.w * scale_log2e;
    }}

    float o[4][2];
    float m_max[4], l_sum[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        m_max[r] = -INFINITY; l_sum[r] = 0.0f;
        o[r][0] = 0.0f; o[r][1] = 0.0f;
    }}

    for (int k0 = k_start; k0 < k_end; k0 += 32) {{
        for (int idx = tid; idx < 32 * 16; idx += {threads}) {{
            int kl = idx >> 4;
            int c4 = (idx & 15) * 4;
            int kr = k0 + kl;
            float4 kv = (kr < k_end) ? jt_skv_ld4_f32(kb + (long long)kr * kss + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = (kr < k_end) ? jt_skv_ld4_f32(vb + (long long)kr * vss + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            sK[c4 + 0][kl] = kv.x; sK[c4 + 1][kl] = kv.y;
            sK[c4 + 2][kl] = kv.z; sK[c4 + 3][kl] = kv.w;
            sV[kl][c4 + 0] = vv.x; sV[kl][c4 + 1] = vv.y;
            sV[kl][c4 + 2] = vv.z; sV[kl][c4 + 3] = vv.w;
        }}
        __syncthreads();

        float s[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int d = 0; d < 64; ++d) {{
            float kv = sK[d][lane];
            s[0] = fmaf(sQ[warp * 4 + 0][d], kv, s[0]);
            s[1] = fmaf(sQ[warp * 4 + 1][d], kv, s[1]);
            s[2] = fmaf(sQ[warp * 4 + 2][d], kv, s[2]);
            s[3] = fmaf(sQ[warp * 4 + 3][d], kv, s[3]);
        }}
        if (k0 + lane >= k_end) s[0] = s[1] = s[2] = s[3] = -INFINITY;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {{
            float rmax = s[r];
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            float nm = fmaxf(m_max[r], rmax);
            if (nm > -INFINITY) {{
                float alpha = (m_max[r] > -INFINITY) ? jt_skv_exp2f(m_max[r] - nm) : 0.0f;
                m_max[r] = nm;
                l_sum[r] *= alpha;
                o[r][0] *= alpha; o[r][1] *= alpha;
                float p = jt_skv_exp2f(s[r] - nm);
                s[r] = p;
                float psum = p;
                for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
                l_sum[r] += psum;
            }} else {{
                s[r] = 0.0f;
            }}
        }}

        #pragma unroll
        for (int kl = 0; kl < 32; ++kl) {{
            float v0 = sV[kl][lane];
            float v1 = sV[kl][lane + 32];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {{
                float p = __shfl_sync(0xffffffffu, s[r], kl);
                o[r][0] = fmaf(p, v0, o[r][0]);
                o[r][1] = fmaf(p, v1, o[r][1]);
            }}
        }}
        __syncthreads();
    }}

    const long long p_idx = ((long long)bh * n_splits + split) * Lq;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        int qr = warp * 4 + r;
        if (qr < Lq) {{
            O_part[(p_idx + qr) * 64LL + lane] = o[r][0];
            O_part[(p_idx + qr) * 64LL + lane + 32] = o[r][1];
            if (lane == 0) {{
                M_part[p_idx + qr] = m_max[r];
                L_part[p_idx + qr] = l_sum[r];
            }}
        }}
    }}
}}

__global__ __launch_bounds__(64)
static void jt_fp32_splitkv_combine_d64(
        const float* __restrict__ O_part, const float* __restrict__ M_part, const float* __restrict__ L_part,
        float* __restrict__ O, int H, int Lq, int n_splits) {{
    const int qr = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int d = threadIdx.x;
    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {{
        float m = M_part[((long long)bh * n_splits + s) * Lq + qr];
        m_max = fmaxf(m_max, m);
    }}
    float acc = 0.0f, l_tot = 0.0f;
    if (m_max > -INFINITY) {{
        for (int s = 0; s < n_splits; ++s) {{
            long long idx = ((long long)bh * n_splits + s) * Lq + qr;
            float ms = M_part[idx];
            if (ms > -INFINITY) {{
                float w = jt_skv_exp2f(ms - m_max);
                acc += O_part[idx * 64LL + d] * w;
                l_tot += L_part[idx] * w;
            }}
        }}
    }}
    O[{out_offset} + d] = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
}}
}} // namespace jittor
"""


@lru_cache(maxsize=32)
def _fp16_mma_fa2_header(is_causal, seq_major_out, aligned_qkv=True, prescale_q=True):
    bm = 128
    threads = 256
    q_iters = (bm * 8) // threads
    causal_k_tiles = f"((min(Lk, q_block + {bm}) + 63) >> 6)" if is_causal else "((Lk + 63) >> 6)"
    full_k_tiles = "min(Lk >> 6, q_block >> 6)" if is_causal else "(Lk >> 6)"
    causal_flag = "true" if is_causal else "false"
    stype = "int" if aligned_qkv else "long long"
    out_offset = (
        "((long long)b * Lq + r0) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + r0) * 64LL"
    )
    out_offset1 = (
        "((long long)b * Lq + r1) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + r1) * 64LL"
    )
    load_q_body = (
        "jt_fa2_cp16(dst, qb + qr * qss + c * 8);"
        if aligned_qkv else
        "const __half* gp = qb + (long long)qr * qss + c * 8; "
        "if (q_aligned) jt_fa2_cp16(dst, gp); "
        "else *reinterpret_cast<uint4*>(dst) = jt_fa2_ld8(gp);"
    )
    load_kv_full_body = (
        "jt_fa2_cp16(dst + off_ld0, src + (k0 + r_ld0) * ss + c_ld0 * 8);\n"
        "        jt_fa2_cp16(dst + off_ld1, src + (k0 + r_ld1) * ss + c_ld1 * 8);"
        if aligned_qkv else
        "const __half* gp0 = src + (long long)(k0 + r_ld0) * ss + c_ld0 * 8;\n"
        "        const __half* gp1 = src + (long long)(k0 + r_ld1) * ss + c_ld1 * 8;\n"
        "        if (aligned) { jt_fa2_cp16(dst + off_ld0, gp0); jt_fa2_cp16(dst + off_ld1, gp1); }\n"
        "        else { *reinterpret_cast<uint4*>(dst + off_ld0) = jt_fa2_ld8(gp0); *reinterpret_cast<uint4*>(dst + off_ld1) = jt_fa2_ld8(gp1); }"
    )
    load_kv_safe_body = (
        "if (k0 + r_ld0 < Lk) jt_fa2_cp16(dst + off_ld0, src + (k0 + r_ld0) * ss + c_ld0 * 8);\n"
        "        else *reinterpret_cast<uint4*>(dst + off_ld0) = make_uint4(0, 0, 0, 0);\n"
        "        if (k0 + r_ld1 < Lk) jt_fa2_cp16(dst + off_ld1, src + (k0 + r_ld1) * ss + c_ld1 * 8);\n"
        "        else *reinterpret_cast<uint4*>(dst + off_ld1) = make_uint4(0, 0, 0, 0);"
        if aligned_qkv else
        "if (k0 + r_ld0 < Lk) {\n"
        "            const __half* gp0 = src + (long long)(k0 + r_ld0) * ss + c_ld0 * 8;\n"
        "            if (aligned) jt_fa2_cp16(dst + off_ld0, gp0); else *reinterpret_cast<uint4*>(dst + off_ld0) = jt_fa2_ld8(gp0);\n"
        "        } else *reinterpret_cast<uint4*>(dst + off_ld0) = make_uint4(0, 0, 0, 0);\n"
        "        if (k0 + r_ld1 < Lk) {\n"
        "            const __half* gp1 = src + (long long)(k0 + r_ld1) * ss + c_ld1 * 8;\n"
        "            if (aligned) jt_fa2_cp16(dst + off_ld1, gp1); else *reinterpret_cast<uint4*>(dst + off_ld1) = jt_fa2_ld8(gp1);\n"
        "        } else *reinterpret_cast<uint4*>(dst + off_ld1) = make_uint4(0, 0, 0, 0);"
    )
    align_decls = "" if aligned_qkv else """
    const bool q_aligned = ((reinterpret_cast<uintptr_t>(qb) & 15u) == 0) && ((qss & 7LL) == 0);
    const bool k_aligned = ((reinterpret_cast<uintptr_t>(kb) & 15u) == 0) && ((kss & 7LL) == 0);
    const bool v_aligned = ((reinterpret_cast<uintptr_t>(vb) & 15u) == 0) && ((vss & 7LL) == 0);"""
    ld8_helper = "" if aligned_qkv else """
__device__ __forceinline__ uint4 jt_fa2_ld8(const __half* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0)
        return *reinterpret_cast<const uint4*>(ptr);
    uint4 out;
    __half* dst = reinterpret_cast<__half*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = ptr[i];
    return out;
}"""
    load_sig = (
        "(int k0, const __half* src, int ss, __half* dst)"
        if aligned_qkv else
        "(int k0, const __half* src, long long ss, bool aligned, __half* dst)"
    )
    call_k_full = lambda kexpr, dst: f"load_full({kexpr}, kb, kss, {dst});" if aligned_qkv else f"load_full({kexpr}, kb, kss, k_aligned, {dst});"
    call_k_safe = lambda kexpr, dst: f"load_safe({kexpr}, kb, kss, {dst});" if aligned_qkv else f"load_safe({kexpr}, kb, kss, k_aligned, {dst});"
    call_v_full = lambda kexpr, dst: f"load_full({kexpr}, vb, vss, {dst});" if aligned_qkv else f"load_full({kexpr}, vb, vss, v_aligned, {dst});"
    call_v_safe = lambda kexpr, dst: f"load_safe({kexpr}, vb, vss, {dst});" if aligned_qkv else f"load_safe({kexpr}, vb, vss, v_aligned, {dst});"

    prescale_q_code = """
    {
        __half2 hs = __float2half2_rn(scale_log2e);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2 v = __hmul2(*reinterpret_cast<__half2*>(&q_reg[kt][j]), hs);
                q_reg[kt][j] = *reinterpret_cast<uint32_t*>(&v);
            }
    }""" if prescale_q else ""
    sc_mul = "" if prescale_q else " * scale_log2e"
    sc_arg = (lambda x, nm: f"{x} + {nm}") if prescale_q else (lambda x, nm: f"fmaf({x}, scale_log2e, {nm})")

    return f"""
#include <cuda_fp16.h>
namespace jittor {{
__device__ __forceinline__ float jt_fa2_exp2f(float x) {{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}}
__device__ __forceinline__ void jt_fa2_cp16(void* smem_ptr, const void* gmem_ptr) {{
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(gmem_ptr));
}}
__device__ __forceinline__ void jt_fa2_mma_f16(
        uint32_t& d0, uint32_t& d1,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {{
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{{%0, %1}}, {{%2, %3, %4, %5}}, {{%6, %7}}, {{%0, %1}};\\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}}
__device__ __forceinline__ void jt_fa2_ldm4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {{
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}}
__device__ __forceinline__ void jt_fa2_ldm4_t(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {{
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}}
__device__ __forceinline__ int jt_fa2_swz(int row, int col_chunk) {{
    return (col_chunk ^ (row & 7)) * 8;
}}
{ld8_helper}

__global__ __launch_bounds__({threads}, 2)
static void jt_fp16_mma_fa2_d64(
        const __half* __restrict__ Q, {stype} qsb, {stype} qsh, {stype} qss,
        const __half* __restrict__ K, {stype} ksb, {stype} ksh, {stype} kss,
        const __half* __restrict__ V, {stype} vsb, {stype} vsh, {stype} vss,
        __half* __restrict__ O,
        int H, int Lq, int Lk, float scale_log2e) {{
    const int q_block = blockIdx.x * {bm};
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __half* qb = Q + ({stype})b * qsb + ({stype})h * qsh;
    const __half* kb = K + ({stype})b * ksb + ({stype})h * ksh;
    const __half* vb = V + ({stype})b * vsb + ({stype})h * vsh;
    {align_decls}

    extern __shared__ __align__(16) __half smem[];
    __half* sK0 = smem;
    __half* sK1 = smem + 4096;
    __half* sV0 = smem + 8192;
    __half* sV1 = smem + 12288;

    #pragma unroll
    for (int i = 0; i < {q_iters}; ++i) {{
        int idx = tid + i * {threads};
        int r = idx >> 3;
        int c = idx & 7;
        int qr = q_block + r;
        __half* dst = smem + r * 64 + jt_fa2_swz(r, c);
        if (qr < Lq) {{
            {load_q_body}
        }} else {{
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }}
    }}
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;\\n");
    __syncthreads();

    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {{
        int r = warp * 16 + (lane & 15);
        int c = kt * 2 + ((lane >> 4) & 1);
        jt_fa2_ldm4(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    smem + r * 64 + jt_fa2_swz(r, c));
    }}
    {prescale_q_code}
    __syncthreads();

    const int r_ld0 = tid >> 3, c_ld0 = tid & 7;
    const int r_ld1 = (tid + 256) >> 3, c_ld1 = (tid + 256) & 7;
    const int off_ld0 = r_ld0 * 64 + jt_fa2_swz(r_ld0, c_ld0);
    const int off_ld1 = r_ld1 * 64 + jt_fa2_swz(r_ld1, c_ld1);

    auto load_full = [&]{load_sig} {{
        {load_kv_full_body}
        asm volatile("cp.async.commit_group;\\n");
    }};
    auto load_safe = [&]{load_sig} {{
        {load_kv_safe_body}
        asm volatile("cp.async.commit_group;\\n");
    }};

    uint32_t oh[8][2];
    #pragma unroll
    for (int j = 0; j < 8; ++j) oh[j][0] = oh[j][1] = 0u;
    float m_scaled[2] = {{-INFINITY, -INFINITY}};
    float l_sum[2] = {{0.0f, 0.0f}};

    const int n_tiles = {causal_k_tiles};
    const int full_tiles = {full_k_tiles};
    const int r0 = q_block + warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int col_in_tile = (lane & 3) * 2;
    const int ldm_r = lane & 15;
    const int ldm_c_hi = (lane >> 4) & 1;

    auto run_qk = [&](const __half* curK, uint32_t sh[8][2]) {{
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh[j][0] = sh[j][1] = 0u;
        uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
        jt_fa2_ldm4(b0, b2, b1, b3, curK + ldm_r * 64 + jt_fa2_swz(ldm_r, ldm_c_hi));
        #pragma unroll
        for (int step = 0; step < 16; ++step) {{
            int kt = step >> 2, nt = step & 3;
            if (step + 1 < 16) {{
                int nkt = (step + 1) >> 2, nnt = (step + 1) & 3;
                int nr = nnt * 16 + ldm_r;
                int nc = nkt * 2 + ldm_c_hi;
                jt_fa2_ldm4(nb0, nb2, nb1, nb3, curK + nr * 64 + jt_fa2_swz(nr, nc));
            }}
            jt_fa2_mma_f16(sh[nt*2+0][0], sh[nt*2+0][1], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            jt_fa2_mma_f16(sh[nt*2+1][0], sh[nt*2+1][1], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }}
    }};

    auto run_pv = [&](const __half* curV, const uint32_t p_reg[4][4]) {{
        uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
        jt_fa2_ldm4_t(b0, b1, b2, b3, curV + ldm_r * 64 + jt_fa2_swz(ldm_r, ldm_c_hi));
        #pragma unroll
        for (int step = 0; step < 16; ++step) {{
            int kt = step >> 2, nt = step & 3;
            if (step + 1 < 16) {{
                int nkt = (step + 1) >> 2, nnt = (step + 1) & 3;
                int nr = nkt * 16 + ldm_r;
                int nc = nnt * 2 + ldm_c_hi;
                jt_fa2_ldm4_t(nb0, nb1, nb2, nb3, curV + nr * 64 + jt_fa2_swz(nr, nc));
            }}
            jt_fa2_mma_f16(oh[nt*2+0][0], oh[nt*2+0][1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b0, b1);
            jt_fa2_mma_f16(oh[nt*2+1][0], oh[nt*2+1][1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }}
    }};

    if (n_tiles > 0) {{
        if (full_tiles > 0) {{ {call_k_full("0", "sK0")} }}
        else                {{ {call_k_safe("0", "sK0")} }}
    }}

    for (int t = 0; t < full_tiles; ++t) {{
        const int k0 = t * 64;
        __half* curK = (t & 1) ? sK1 : sK0;
        __half* curV = (t & 1) ? sV1 : sV0;
        __half* nxtK = (t & 1) ? sK0 : sK1;
        {call_v_full("k0", "curV")}
        if (t + 1 < full_tiles)   {{ {call_k_full("k0 + 64", "nxtK")} }}
        else if (t + 1 < n_tiles) {{ {call_k_safe("k0 + 64", "nxtK")} }}
        if (t + 1 < n_tiles) asm volatile("cp.async.wait_group 2;\\n");
        else                 asm volatile("cp.async.wait_group 1;\\n");
        __syncthreads();

        uint32_t sh[8][2];
        run_qk(curK, sh);

        __half2 m0 = *reinterpret_cast<__half2*>(&sh[0][0]);
        __half2 m1 = *reinterpret_cast<__half2*>(&sh[0][1]);
        #pragma unroll
        for (int j = 1; j < 8; ++j) {{
            m0 = __hmax2(m0, *reinterpret_cast<__half2*>(&sh[j][0]));
            m1 = __hmax2(m1, *reinterpret_cast<__half2*>(&sh[j][1]));
        }}
        float2 mf0 = __half22float2(m0), mf1 = __half22float2(m1);
        float rmax[2] = {{fmaxf(mf0.x, mf0.y){sc_mul}, fmaxf(mf1.x, mf1.y){sc_mul}}};
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
            float target_m = rmax[r];
            bool do_rescale = (target_m > m_scaled[r]);
            if (!do_rescale && l_sum[r] >= 32.0f) {{
                target_m = m_scaled[r] + 3.0f;
                do_rescale = true;
            }}
            if (do_rescale) {{
                float a = (m_scaled[r] > -INFINITY) ? jt_fa2_exp2f(m_scaled[r] - target_m) : 0.0f;
                m_scaled[r] = target_m;
                l_sum[r] *= a;
                __half2 ha = __float2half2_rn(a);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {{
                    __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&oh[j][r]), ha);
                    oh[j][r] = *reinterpret_cast<uint32_t*>(&v0);
                }}
            }}
        }}

        const float neg_m0 = -m_scaled[0], neg_m1 = -m_scaled[1];
        uint32_t p_reg[4][4];
        float psum[2] = {{0.0f, 0.0f}};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {{
            float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+0][0]));
            float2 a1 = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+0][1]));
            float2 b0f = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+1][0]));
            float2 b1f = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+1][1]));
            float p00 = jt_fa2_exp2f({sc_arg("a0.x", "neg_m0")});
            float p01 = jt_fa2_exp2f({sc_arg("a0.y", "neg_m0")});
            float p10 = jt_fa2_exp2f({sc_arg("a1.x", "neg_m1")});
            float p11 = jt_fa2_exp2f({sc_arg("a1.y", "neg_m1")});
            float p02 = jt_fa2_exp2f({sc_arg("b0f.x", "neg_m0")});
            float p03 = jt_fa2_exp2f({sc_arg("b0f.y", "neg_m0")});
            float p12 = jt_fa2_exp2f({sc_arg("b1f.x", "neg_m1")});
            float p13 = jt_fa2_exp2f({sc_arg("b1f.y", "neg_m1")});
            psum[0] += (p00 + p01) + (p02 + p03);
            psum[1] += (p10 + p11) + (p12 + p13);
            __half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
            __half2 h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
            p_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            p_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            p_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
            p_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            l_sum[r] += psum[r];
        }}

        if (t + 1 < n_tiles) asm volatile("cp.async.wait_group 1;\\n");
        else                 asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();
        run_pv(curV, p_reg);
    }}

    for (int t = full_tiles; t < n_tiles; ++t) {{
        const int k0 = t * 64;
        __half* curK = (t & 1) ? sK1 : sK0;
        __half* curV = (t & 1) ? sV1 : sV0;
        __half* nxtK = (t & 1) ? sK0 : sK1;
        {call_v_safe("k0", "curV")}
        if (t + 1 < n_tiles) {{ {call_k_safe("k0 + 64", "nxtK")} }}
        if (t + 1 < n_tiles) asm volatile("cp.async.wait_group 2;\\n");
        else                 asm volatile("cp.async.wait_group 1;\\n");
        __syncthreads();

        uint32_t sh[8][2];
        run_qk(curK, sh);

        float rmax[2] = {{-INFINITY, -INFINITY}};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {{
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&sh[j][0]));
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&sh[j][1]));
            int c0 = k0 + j * 8 + col_in_tile;
            if (c0 < Lk && (!{causal_flag} || c0 <= r0))         rmax[0] = fmaxf(rmax[0], f0.x{sc_mul});
            if (c0 + 1 < Lk && (!{causal_flag} || c0 + 1 <= r0)) rmax[0] = fmaxf(rmax[0], f0.y{sc_mul});
            if (c0 < Lk && (!{causal_flag} || c0 <= r1))         rmax[1] = fmaxf(rmax[1], f1.x{sc_mul});
            if (c0 + 1 < Lk && (!{causal_flag} || c0 + 1 <= r1)) rmax[1] = fmaxf(rmax[1], f1.y{sc_mul});
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
            float target_m = rmax[r];
            bool do_rescale = (target_m > m_scaled[r]);
            if (!do_rescale && l_sum[r] >= 32.0f) {{
                target_m = m_scaled[r] + 3.0f;
                do_rescale = true;
            }}
            if (do_rescale) {{
                float a = (m_scaled[r] > -INFINITY) ? jt_fa2_exp2f(m_scaled[r] - target_m) : 0.0f;
                m_scaled[r] = target_m;
                l_sum[r] *= a;
                __half2 ha = __float2half2_rn(a);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {{
                    __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&oh[j][r]), ha);
                    oh[j][r] = *reinterpret_cast<uint32_t*>(&v0);
                }}
            }}
        }}

        const float neg_m0 = -m_scaled[0], neg_m1 = -m_scaled[1];
        uint32_t p_reg[4][4];
        float psum[2] = {{0.0f, 0.0f}};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {{
            float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+0][0]));
            float2 a1 = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+0][1]));
            float2 b0f = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+1][0]));
            float2 b1f = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+1][1]));
            int ca = k0 + (kt * 2) * 8 + col_in_tile;
            int cb = ca + 8;
            float p00 = (ca < Lk && (!{causal_flag} || ca <= r0))         ? jt_fa2_exp2f({sc_arg("a0.x", "neg_m0")}) : 0.0f;
            float p01 = (ca + 1 < Lk && (!{causal_flag} || ca + 1 <= r0)) ? jt_fa2_exp2f({sc_arg("a0.y", "neg_m0")}) : 0.0f;
            float p10 = (ca < Lk && (!{causal_flag} || ca <= r1))         ? jt_fa2_exp2f({sc_arg("a1.x", "neg_m1")}) : 0.0f;
            float p11 = (ca + 1 < Lk && (!{causal_flag} || ca + 1 <= r1)) ? jt_fa2_exp2f({sc_arg("a1.y", "neg_m1")}) : 0.0f;
            float p02 = (cb < Lk && (!{causal_flag} || cb <= r0))         ? jt_fa2_exp2f({sc_arg("b0f.x", "neg_m0")}) : 0.0f;
            float p03 = (cb + 1 < Lk && (!{causal_flag} || cb + 1 <= r0)) ? jt_fa2_exp2f({sc_arg("b0f.y", "neg_m0")}) : 0.0f;
            float p12 = (cb < Lk && (!{causal_flag} || cb <= r1))         ? jt_fa2_exp2f({sc_arg("b1f.x", "neg_m1")}) : 0.0f;
            float p13 = (cb + 1 < Lk && (!{causal_flag} || cb + 1 <= r1)) ? jt_fa2_exp2f({sc_arg("b1f.y", "neg_m1")}) : 0.0f;
            psum[0] += (p00 + p01) + (p02 + p03);
            psum[1] += (p10 + p11) + (p12 + p13);
            __half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
            __half2 h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
            p_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            p_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            p_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
            p_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            l_sum[r] += psum[r];
        }}

        if (t + 1 < n_tiles) asm volatile("cp.async.wait_group 1;\\n");
        else                 asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();
        run_pv(curV, p_reg);
    }}

    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
        if (r0 < Lq) {{
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&oh[j][0]));
            *reinterpret_cast<__half2*>(O + {out_offset} + j * 8 + col_in_tile) = __floats2half2_rn(f0.x * inv0, f0.y * inv0);
        }}
        if (r1 < Lq) {{
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&oh[j][1]));
            *reinterpret_cast<__half2*>(O + {out_offset1} + j * 8 + col_in_tile) = __floats2half2_rn(f1.x * inv1, f1.y * inv1);
        }}
    }}
}}
}} // namespace jittor
"""


@lru_cache(maxsize=64)
def _fp16_lowbh_mma_fa2_d64_header(
        is_causal, seq_major_out, fused_rope=False, cs_fp32=False,
        aligned_fast=True, prescale_q=True, bm=64):
    threads = bm * 2
    q_iters = (bm * 8) // threads       # 4
    kv_iters = (64 * 8) // threads      # 4 for bm=64, 8 for bm=32
    causal_flag = "true" if is_causal else "false"
    causal_k_tiles = f"((min(Lk, q_block + {bm}) + 63) >> 6)" if is_causal else "((Lk + 63) >> 6)"
    full_k_tiles = "min(Lk >> 6, q_block >> 6)" if is_causal else "(Lk >> 6)"
    stype = "int" if aligned_fast else "long long"
    out_offset0 = (
        "((long long)b * Lq + r0) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + r0) * 64LL"
    )
    out_offset1 = (
        "((long long)b * Lq + r1) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + r1) * 64LL"
    )
    cs_type = "float" if cs_fp32 else "__half"
    rope_params = (
        f",\n        const {cs_type}* __restrict__ COS, {stype} csb, {stype} csh, {stype} css,"
        f"\n        const {cs_type}* __restrict__ SIN, {stype} ssb, {stype} ssh, {stype} sss,"
        f"\n        int npt"
        if fused_rope else ""
    )
    rope_base_decls = (
        f"\n    const {cs_type}* cb = COS + ({stype})b * csb + ({stype})h * csh;"
        f"\n    const {cs_type}* sb = SIN + ({stype})b * ssb + ({stype})h * ssh;"
        if fused_rope else ""
    )
    ld8_expr = (lambda p: f"*reinterpret_cast<const uint4*>({p})") if aligned_fast else (lambda p: f"jt_lowbh_ld8({p})")
    ld8_helper = "" if aligned_fast else """
__device__ __forceinline__ uint4 jt_lowbh_ld8(const __half* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0)
        return *reinterpret_cast<const uint4*>(ptr);
    uint4 out;
    __half* dst = reinterpret_cast<__half*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = ptr[i];
    return out;
}"""

    if fused_rope and not cs_fp32:
        rope_apply_fn = f"""
__device__ __forceinline__ uint4 jt_lowbh_apply_rope8(
        uint4 x_raw, const __half* cp, const __half* sp) {{
    uint4 c_raw = {ld8_expr("cp")};
    uint4 s_raw = {ld8_expr("sp")};
    uint32_t* xu = reinterpret_cast<uint32_t*>(&x_raw);
    const __half2* ch = reinterpret_cast<const __half2*>(&c_raw);
    const __half2* sh = reinterpret_cast<const __half2*>(&s_raw);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {{
        uint32_t xrot_u = __byte_perm(xu[p], 0u, 0x1032u) ^ 0x00008000u;
        __half2 y = __hfma2(
            *reinterpret_cast<const __half2*>(&xrot_u), sh[p],
            __hmul2(*reinterpret_cast<const __half2*>(&xu[p]), ch[p]));
        xu[p] = *reinterpret_cast<const uint32_t*>(&y);
    }}
    return x_raw;
}}"""
    elif fused_rope and cs_fp32:
        rope_apply_fn = """
__device__ __forceinline__ uint4 jt_lowbh_apply_rope8(
        uint4 x_raw, const float* cp, const float* sp) {
    __half2* xh = reinterpret_cast<__half2*>(&x_raw);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 xv = __half22float2(xh[p]);
        float c0 = cp[p * 2], c1 = cp[p * 2 + 1];
        float s0 = sp[p * 2], s1 = sp[p * 2 + 1];
        xh[p] = __floats2half2_rn(xv.x * c0 - xv.y * s0,
                                  xv.y * c1 + xv.x * s1);
    }
    return x_raw;
}"""
    else:
        rope_apply_fn = ""

    load_q_inner = (
        f"""uint4 qv = {ld8_expr(f"qb + ({stype})qr * qss + c * 8")};
            if (qr >= npt) {{
                int rp = qr - npt;
                qv = jt_lowbh_apply_rope8(qv, cb + ({stype})rp * css + c * 8,
                                              sb + ({stype})rp * sss + c * 8);
            }}
            *reinterpret_cast<uint4*>(dst) = qv;"""
        if fused_rope else
        f"""*reinterpret_cast<uint4*>(dst) = {ld8_expr(f"qb + ({stype})qr * qss + c * 8")};"""
    )

    if aligned_fast:
        align_decls = ""
        load_v_full = f"""
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * {threads};
            int r = idx >> 3;
            int c = idx & 7;
            jt_lowbh_cp16(sV + r * 64 + jt_lowbh_swz(r, c), vb + ({stype})(k0 + r) * vss + c * 8);
        }}
        asm volatile("cp.async.commit_group;\\n");"""
        load_v_safe = f"""
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * {threads};
            int r = idx >> 3;
            int c = idx & 7;
            int kr = k0 + r;
            __half* dp = sV + r * 64 + jt_lowbh_swz(r, c);
            if (kr < Lk) jt_lowbh_cp16(dp, vb + ({stype})kr * vss + c * 8);
            else *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
        }}
        asm volatile("cp.async.commit_group;\\n");"""
        wait_v = 'asm volatile("cp.async.wait_group 0;\\n");\n        __syncthreads();'
    else:
        align_decls = (
            "" if fused_rope else
            "\n    const bool k_aligned = ((reinterpret_cast<uintptr_t>(kb) & 15u) == 0) && ((kss & 7LL) == 0);"
        ) + "\n    const bool v_aligned = ((reinterpret_cast<uintptr_t>(vb) & 15u) == 0) && ((vss & 7LL) == 0);"
        load_v_full = f"""
        if (v_aligned) {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * {threads};
                int r = idx >> 3;
                int c = idx & 7;
                jt_lowbh_cp16(sV + r * 64 + jt_lowbh_swz(r, c), vb + (long long)(k0 + r) * vss + c * 8);
            }}
            asm volatile("cp.async.commit_group;\\n");
        }} else {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * {threads};
                int r = idx >> 3;
                int c = idx & 7;
                *reinterpret_cast<uint4*>(sV + r * 64 + jt_lowbh_swz(r, c)) =
                    jt_lowbh_ld8(vb + (long long)(k0 + r) * vss + c * 8);
            }}
        }}"""
        load_v_safe = f"""
        if (v_aligned) {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * {threads};
                int r = idx >> 3;
                int c = idx & 7;
                int kr = k0 + r;
                __half* dp = sV + r * 64 + jt_lowbh_swz(r, c);
                if (kr < Lk) jt_lowbh_cp16(dp, vb + (long long)kr * vss + c * 8);
                else *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }}
            asm volatile("cp.async.commit_group;\\n");
        }} else {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * {threads};
                int r = idx >> 3;
                int c = idx & 7;
                int kr = k0 + r;
                __half* dp = sV + r * 64 + jt_lowbh_swz(r, c);
                if (kr < Lk) *reinterpret_cast<uint4*>(dp) = jt_lowbh_ld8(vb + (long long)kr * vss + c * 8);
                else *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }}
        }}"""
        wait_v = 'if (v_aligned) asm volatile("cp.async.wait_group 0;\\n");\n        __syncthreads();'

    if fused_rope:
        tile_load_full = load_v_full + f"""
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * {threads};
            int r = idx >> 3;
            int c = idx & 7;
            int kr = k0 + r;
            uint4 kv = {ld8_expr(f"kb + ({stype})kr * kss + c * 8")};
            if (kr >= npt) {{
                int rp = kr - npt;
                kv = jt_lowbh_apply_rope8(kv, cb + ({stype})rp * css + c * 8,
                                              sb + ({stype})rp * sss + c * 8);
            }}
            *reinterpret_cast<uint4*>(sK + r * 64 + jt_lowbh_swz(r, c)) = kv;
        }}
        __syncthreads();"""
        tile_load_safe = load_v_safe + f"""
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * {threads};
            int r = idx >> 3;
            int c = idx & 7;
            int kr = k0 + r;
            __half* dp = sK + r * 64 + jt_lowbh_swz(r, c);
            if (kr < Lk) {{
                uint4 kv = {ld8_expr(f"kb + ({stype})kr * kss + c * 8")};
                if (kr >= npt) {{
                    int rp = kr - npt;
                    kv = jt_lowbh_apply_rope8(kv, cb + ({stype})rp * css + c * 8,
                                                  sb + ({stype})rp * sss + c * 8);
                }}
                *reinterpret_cast<uint4*>(dp) = kv;
            }} else {{
                *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }}
        }}
        __syncthreads();"""
    elif aligned_fast:
        tile_load_full = f"""
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * {threads};
            int r = idx >> 3;
            int c = idx & 7;
            jt_lowbh_cp16(sK + r * 64 + jt_lowbh_swz(r, c), kb + ({stype})(k0 + r) * kss + c * 8);
        }}
        asm volatile("cp.async.commit_group;\\n");""" + load_v_full + """
        asm volatile("cp.async.wait_group 1;\\n");
        __syncthreads();"""
        tile_load_safe = f"""
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * {threads};
            int r = idx >> 3;
            int c = idx & 7;
            int kr = k0 + r;
            __half* dp = sK + r * 64 + jt_lowbh_swz(r, c);
            if (kr < Lk) jt_lowbh_cp16(dp, kb + ({stype})kr * kss + c * 8);
            else *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
        }}
        asm volatile("cp.async.commit_group;\\n");""" + load_v_safe + """
        asm volatile("cp.async.wait_group 1;\\n");
        __syncthreads();"""
    else:
        tile_load_full = f"""
        if (k_aligned) {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * {threads};
                int r = idx >> 3;
                int c = idx & 7;
                jt_lowbh_cp16(sK + r * 64 + jt_lowbh_swz(r, c), kb + (long long)(k0 + r) * kss + c * 8);
            }}
            asm volatile("cp.async.commit_group;\\n");
        }} else {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * {threads};
                int r = idx >> 3;
                int c = idx & 7;
                *reinterpret_cast<uint4*>(sK + r * 64 + jt_lowbh_swz(r, c)) =
                    jt_lowbh_ld8(kb + (long long)(k0 + r) * kss + c * 8);
            }}
        }}""" + load_v_full + """
        if (k_aligned) {
            if (v_aligned) asm volatile("cp.async.wait_group 1;\\n");
            else asm volatile("cp.async.wait_group 0;\\n");
        }
        __syncthreads();"""
        tile_load_safe = f"""
        if (k_aligned) {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * {threads};
                int r = idx >> 3;
                int c = idx & 7;
                int kr = k0 + r;
                __half* dp = sK + r * 64 + jt_lowbh_swz(r, c);
                if (kr < Lk) jt_lowbh_cp16(dp, kb + (long long)kr * kss + c * 8);
                else *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }}
            asm volatile("cp.async.commit_group;\\n");
        }} else {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * {threads};
                int r = idx >> 3;
                int c = idx & 7;
                int kr = k0 + r;
                __half* dp = sK + r * 64 + jt_lowbh_swz(r, c);
                if (kr < Lk) *reinterpret_cast<uint4*>(dp) = jt_lowbh_ld8(kb + (long long)kr * kss + c * 8);
                else *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }}
        }}""" + load_v_safe + """
        if (k_aligned) {
            if (v_aligned) asm volatile("cp.async.wait_group 1;\\n");
            else asm volatile("cp.async.wait_group 0;\\n");
        }
        __syncthreads();"""

    prescale_q_code = """
    {
        __half2 hs = __float2half2_rn(scale_log2e);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2 v = __hmul2(*reinterpret_cast<__half2*>(&q_reg[kt][j]), hs);
                q_reg[kt][j] = *reinterpret_cast<uint32_t*>(&v);
            }
    }""" if prescale_q else ""
    sc_mul = "" if prescale_q else " * scale_log2e"
    sc_arg = (lambda x, nm: f"{x} + {nm}") if prescale_q else (lambda x, nm: f"fmaf({x}, scale_log2e, {nm})")

    return f"""
#include <cuda_fp16.h>
namespace jittor {{
__device__ __forceinline__ float jt_lowbh_exp2f(float x) {{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}}
__device__ __forceinline__ void jt_lowbh_cp16(void* smem_ptr, const void* gmem_ptr) {{
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(gmem_ptr));
}}
{ld8_helper}
__device__ __forceinline__ void jt_lowbh_mma_f16(
        uint32_t& d0, uint32_t& d1,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {{
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{{%0, %1}}, {{%2, %3, %4, %5}}, {{%6, %7}}, {{%0, %1}};\\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}}
__device__ __forceinline__ void jt_lowbh_ldm4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {{
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}}
__device__ __forceinline__ void jt_lowbh_ldm4_t(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {{
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}}
__device__ __forceinline__ int jt_lowbh_swz(int row, int col_chunk) {{
    return (col_chunk ^ (row & 7)) * 8;
}}
{rope_apply_fn}

__global__ __launch_bounds__({threads}, 4)
static void jt_fp16_lowbh_mma_fa2_d64(
        const __half* __restrict__ Q, {stype} qsb, {stype} qsh, {stype} qss,
        const __half* __restrict__ K, {stype} ksb, {stype} ksh, {stype} kss,
        const __half* __restrict__ V, {stype} vsb, {stype} vsh, {stype} vss,
        __half* __restrict__ O,
        int H, int Lq, int Lk, float scale_log2e{rope_params}) {{
    const int q_block = blockIdx.x * {bm};
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __half* qb = Q + ({stype})b * qsb + ({stype})h * qsh;
    const __half* kb = K + ({stype})b * ksb + ({stype})h * ksh;
    const __half* vb = V + ({stype})b * vsb + ({stype})h * vsh;{rope_base_decls}{align_decls}

    __shared__ __align__(16) __half smem[8192];
    __half* sK = smem;
    __half* sV = smem + 4096;

    // Load BMx64 Q tile into smem[0..BM*64-1]
    #pragma unroll
    for (int i = 0; i < {q_iters}; ++i) {{
        int idx = tid + i * {threads};
        int r = idx >> 3;
        int c = idx & 7;
        int qr = q_block + r;
        __half* dst = smem + r * 64 + jt_lowbh_swz(r, c);
        if (qr < Lq) {{
            {load_q_inner}
        }} else {{
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }}
    }}
    __syncthreads();

    uint32_t q_reg[4][4];
    const int ldm_r = lane & 15;
    const int ldm_c_hi = (lane >> 4) & 1;
    const int q_ldm_r = warp * 16 + ldm_r;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {{
        int c = kt * 2 + ldm_c_hi;
        jt_lowbh_ldm4(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                      smem + q_ldm_r * 64 + jt_lowbh_swz(q_ldm_r, c));
    }}
    {prescale_q_code}
    __syncthreads();

    uint32_t oh[8][2];
    #pragma unroll
    for (int j = 0; j < 8; ++j) oh[j][0] = oh[j][1] = 0u;
    float m_scaled[2] = {{-INFINITY, -INFINITY}};
    float l_sum[2] = {{0.0f, 0.0f}};

    const int n_tiles = {causal_k_tiles};
    const int full_tiles = {full_k_tiles};
    const int r0 = q_block + warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int col_in_tile = (lane & 3) * 2;

    auto run_qk = [&](uint32_t sh[8][2]) {{
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh[j][0] = sh[j][1] = 0u;
        uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
        jt_lowbh_ldm4(b0, b2, b1, b3, sK + ldm_r * 64 + jt_lowbh_swz(ldm_r, ldm_c_hi));
        #pragma unroll
        for (int step = 0; step < 16; ++step) {{
            int kt = step >> 2, nt = step & 3;
            if (step + 1 < 16) {{
                int nkt = (step + 1) >> 2, nnt = (step + 1) & 3;
                int nr = nnt * 16 + ldm_r;
                int nc = nkt * 2 + ldm_c_hi;
                jt_lowbh_ldm4(nb0, nb2, nb1, nb3, sK + nr * 64 + jt_lowbh_swz(nr, nc));
            }}
            jt_lowbh_mma_f16(sh[nt*2+0][0], sh[nt*2+0][1], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            jt_lowbh_mma_f16(sh[nt*2+1][0], sh[nt*2+1][1], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }}
    }};

    auto run_pv = [&](const uint32_t p_reg[4][4]) {{
        uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
        jt_lowbh_ldm4_t(b0, b1, b2, b3, sV + ldm_r * 64 + jt_lowbh_swz(ldm_r, ldm_c_hi));
        #pragma unroll
        for (int step = 0; step < 16; ++step) {{
            int kt = step >> 2, nt = step & 3;
            if (step + 1 < 16) {{
                int nkt = (step + 1) >> 2, nnt = (step + 1) & 3;
                int nr = nkt * 16 + ldm_r;
                int nc = nnt * 2 + ldm_c_hi;
                jt_lowbh_ldm4_t(nb0, nb1, nb2, nb3, sV + nr * 64 + jt_lowbh_swz(nr, nc));
            }}
            jt_lowbh_mma_f16(oh[nt*2+0][0], oh[nt*2+0][1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b0, b1);
            jt_lowbh_mma_f16(oh[nt*2+1][0], oh[nt*2+1][1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }}
    }};

    for (int t = 0; t < full_tiles; ++t) {{
        const int k0 = t * 64;
        {tile_load_full}

        uint32_t sh[8][2];
        run_qk(sh);

        __half2 m0 = *reinterpret_cast<__half2*>(&sh[0][0]);
        __half2 m1 = *reinterpret_cast<__half2*>(&sh[0][1]);
        #pragma unroll
        for (int j = 1; j < 8; ++j) {{
            m0 = __hmax2(m0, *reinterpret_cast<__half2*>(&sh[j][0]));
            m1 = __hmax2(m1, *reinterpret_cast<__half2*>(&sh[j][1]));
        }}
        float2 mf0 = __half22float2(m0), mf1 = __half22float2(m1);
        float rmax[2] = {{fmaxf(mf0.x, mf0.y){sc_mul}, fmaxf(mf1.x, mf1.y){sc_mul}}};
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
            float target_m = rmax[r];
            bool do_rescale = (target_m > m_scaled[r]);
            if (!do_rescale && l_sum[r] >= 32.0f) {{
                target_m = m_scaled[r] + 3.0f;
                do_rescale = true;
            }}
            if (do_rescale) {{
                float a = (m_scaled[r] > -INFINITY) ? jt_lowbh_exp2f(m_scaled[r] - target_m) : 0.0f;
                m_scaled[r] = target_m;
                l_sum[r] *= a;
                __half2 ha = __float2half2_rn(a);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {{
                    __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&oh[j][r]), ha);
                    oh[j][r] = *reinterpret_cast<uint32_t*>(&v0);
                }}
            }}
        }}

        const float neg_m0 = -m_scaled[0], neg_m1 = -m_scaled[1];
        uint32_t p_reg[4][4];
        float psum[2] = {{0.0f, 0.0f}};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {{
            float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+0][0]));
            float2 a1 = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+0][1]));
            float2 b0f = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+1][0]));
            float2 b1f = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+1][1]));
            float p00 = jt_lowbh_exp2f({sc_arg("a0.x", "neg_m0")});
            float p01 = jt_lowbh_exp2f({sc_arg("a0.y", "neg_m0")});
            float p10 = jt_lowbh_exp2f({sc_arg("a1.x", "neg_m1")});
            float p11 = jt_lowbh_exp2f({sc_arg("a1.y", "neg_m1")});
            float p02 = jt_lowbh_exp2f({sc_arg("b0f.x", "neg_m0")});
            float p03 = jt_lowbh_exp2f({sc_arg("b0f.y", "neg_m0")});
            float p12 = jt_lowbh_exp2f({sc_arg("b1f.x", "neg_m1")});
            float p13 = jt_lowbh_exp2f({sc_arg("b1f.y", "neg_m1")});
            psum[0] += (p00 + p01) + (p02 + p03);
            psum[1] += (p10 + p11) + (p12 + p13);
            __half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
            __half2 h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
            p_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            p_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            p_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
            p_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            l_sum[r] += psum[r];
        }}

        {wait_v}
        run_pv(p_reg);
        __syncthreads();
    }}

    for (int t = full_tiles; t < n_tiles; ++t) {{
        const int k0 = t * 64;
        {tile_load_safe}

        uint32_t sh[8][2];
        run_qk(sh);

        float rmax[2] = {{-INFINITY, -INFINITY}};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {{
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&sh[j][0]));
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&sh[j][1]));
            int c0 = k0 + j * 8 + col_in_tile;
            if (c0 < Lk && (!{causal_flag} || c0 <= r0))         rmax[0] = fmaxf(rmax[0], f0.x{sc_mul});
            if (c0 + 1 < Lk && (!{causal_flag} || c0 + 1 <= r0)) rmax[0] = fmaxf(rmax[0], f0.y{sc_mul});
            if (c0 < Lk && (!{causal_flag} || c0 <= r1))         rmax[1] = fmaxf(rmax[1], f1.x{sc_mul});
            if (c0 + 1 < Lk && (!{causal_flag} || c0 + 1 <= r1)) rmax[1] = fmaxf(rmax[1], f1.y{sc_mul});
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
            float target_m = rmax[r];
            bool do_rescale = (target_m > m_scaled[r]);
            if (!do_rescale && l_sum[r] >= 32.0f) {{
                target_m = m_scaled[r] + 3.0f;
                do_rescale = true;
            }}
            if (do_rescale) {{
                float a = (m_scaled[r] > -INFINITY) ? jt_lowbh_exp2f(m_scaled[r] - target_m) : 0.0f;
                m_scaled[r] = target_m;
                l_sum[r] *= a;
                __half2 ha = __float2half2_rn(a);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {{
                    __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&oh[j][r]), ha);
                    oh[j][r] = *reinterpret_cast<uint32_t*>(&v0);
                }}
            }}
        }}

        const float neg_m0 = -m_scaled[0], neg_m1 = -m_scaled[1];
        uint32_t p_reg[4][4];
        float psum[2] = {{0.0f, 0.0f}};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {{
            float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+0][0]));
            float2 a1 = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+0][1]));
            float2 b0f = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+1][0]));
            float2 b1f = __half22float2(*reinterpret_cast<__half2*>(&sh[kt*2+1][1]));
            int ca = k0 + (kt * 2) * 8 + col_in_tile;
            int cb = ca + 8;
            float p00 = (ca < Lk && (!{causal_flag} || ca <= r0))         ? jt_lowbh_exp2f({sc_arg("a0.x", "neg_m0")}) : 0.0f;
            float p01 = (ca + 1 < Lk && (!{causal_flag} || ca + 1 <= r0)) ? jt_lowbh_exp2f({sc_arg("a0.y", "neg_m0")}) : 0.0f;
            float p10 = (ca < Lk && (!{causal_flag} || ca <= r1))         ? jt_lowbh_exp2f({sc_arg("a1.x", "neg_m1")}) : 0.0f;
            float p11 = (ca + 1 < Lk && (!{causal_flag} || ca + 1 <= r1)) ? jt_lowbh_exp2f({sc_arg("a1.y", "neg_m1")}) : 0.0f;
            float p02 = (cb < Lk && (!{causal_flag} || cb <= r0))         ? jt_lowbh_exp2f({sc_arg("b0f.x", "neg_m0")}) : 0.0f;
            float p03 = (cb + 1 < Lk && (!{causal_flag} || cb + 1 <= r0)) ? jt_lowbh_exp2f({sc_arg("b0f.y", "neg_m0")}) : 0.0f;
            float p12 = (cb < Lk && (!{causal_flag} || cb <= r1))         ? jt_lowbh_exp2f({sc_arg("b1f.x", "neg_m1")}) : 0.0f;
            float p13 = (cb + 1 < Lk && (!{causal_flag} || cb + 1 <= r1)) ? jt_lowbh_exp2f({sc_arg("b1f.y", "neg_m1")}) : 0.0f;
            psum[0] += (p00 + p01) + (p02 + p03);
            psum[1] += (p10 + p11) + (p12 + p13);
            __half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
            __half2 h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
            p_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            p_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            p_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
            p_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            l_sum[r] += psum[r];
        }}

        {wait_v}
        run_pv(p_reg);
        __syncthreads();
    }}

    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
        if (r0 < Lq) {{
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&oh[j][0]));
            *reinterpret_cast<__half2*>(O + {out_offset0} + j * 8 + col_in_tile) =
                __floats2half2_rn(f0.x * inv0, f0.y * inv0);
        }}
        if (r1 < Lq) {{
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&oh[j][1]));
            *reinterpret_cast<__half2*>(O + {out_offset1} + j * 8 + col_in_tile) =
                __floats2half2_rn(f1.x * inv1, f1.y * inv1);
        }}
    }}
}}
}} // namespace jittor
"""


@lru_cache(maxsize=64)
def _fp16_short_d64_header(is_causal, seq_major_out, mask_kind=0):
    causal_flag = "true" if is_causal else "false"
    out_offset = (
        "((long long)b * Lq + row) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + row) * 64LL"
    )
    if mask_kind == 1:
        mask_param = ", const bool* __restrict__ mask, long long msb, long long msh, long long msq, long long msk"
        mask_base = "const long long mbase = (long long)b * msb + (long long)h * msh + (long long)row * msq;"
        mask_apply = "if (!mask[mbase + (long long)(k0 + c) * msk]) dot = -INFINITY;"
    elif mask_kind == 2:
        mask_param = ", const float* __restrict__ mask, long long msb, long long msh, long long msq, long long msk"
        mask_base = "const long long mbase = (long long)b * msb + (long long)h * msh + (long long)row * msq;"
        mask_apply = "float mv = mask[mbase + (long long)(k0 + c) * msk]; dot = (mv == -INFINITY) ? -INFINITY : (dot + mv);"
    elif mask_kind == 3:
        mask_param = ", const __half* __restrict__ mask, long long msb, long long msh, long long msq, long long msk"
        mask_base = "const long long mbase = (long long)b * msb + (long long)h * msh + (long long)row * msq;"
        mask_apply = "float mv = __half2float(mask[mbase + (long long)(k0 + c) * msk]); dot = (mv == -INFINITY) ? -INFINITY : (dot + mv);"
    else:
        mask_param = ""
        mask_base = ""
        mask_apply = ""
    return f"""
#include <cuda_fp16.h>
namespace jittor {{
__device__ __forceinline__ float jt_fs16_exp2f(float x) {{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}}
__device__ __forceinline__ float2 jt_fs16_ld2(const __half* ptr) {{
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0)
        return __half22float2(*reinterpret_cast<const __half2*>(ptr));
    return make_float2(__half2float(ptr[0]), __half2float(ptr[1]));
}}
__global__ __launch_bounds__(128)
static void jt_fp16_short_d64(
        const __half* __restrict__ Q, long long qsb, long long qsh, long long qss,
        const __half* __restrict__ K, long long ksb, long long ksh, long long kss,
        const __half* __restrict__ V, long long vsb, long long vsh, long long vss,
        __half* __restrict__ O, int H, int Lq, int Lk, float scale_log2e{mask_param}) {{
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh - b * H;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= Lq) return;

    const __half* qb = Q + (long long)b * qsb + (long long)h * qsh + lane * 2;
    const __half* kb = K + (long long)b * ksb + (long long)h * ksh + lane * 2;
    const __half* vb = V + (long long)b * vsb + (long long)h * vsh + lane * 2;
    {mask_base}

    float2 qv = jt_fs16_ld2(qb + (long long)row * qss);
    qv.x *= scale_log2e; qv.y *= scale_log2e;

    const int kend = {causal_flag} ? min(Lk, row + 1) : Lk;
    float m = -INFINITY, l = 0.0f;
    float2 acc = make_float2(0.0f, 0.0f);

    for (int k0 = 0; k0 < kend; k0 += 4) {{
        float s[4] = {{-INFINITY, -INFINITY, -INFINITY, -INFINITY}};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {{
            if (k0 + c < kend) {{
                float2 kv = jt_fs16_ld2(kb + (long long)(k0 + c) * kss);
                float dot = fmaf(qv.x, kv.x, qv.y * kv.y);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                {mask_apply}
                s[c] = dot;
            }}
        }}
        float tmax = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
        if (tmax == -INFINITY) continue;
        float nm = fmaxf(m, tmax);
        float keep = (m > -INFINITY) ? jt_fs16_exp2f((m - nm){" * 1.4426950408889634f" if mask_kind in (2, 3) else ""}) : 0.0f;
        m = nm;
        acc.x *= keep; acc.y *= keep;
        float psum = 0.0f;
        float p[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {{
            p[c] = (s[c] > -INFINITY) ? jt_fs16_exp2f((s[c] - nm){" * 1.4426950408889634f" if mask_kind in (2, 3) else ""}) : 0.0f;
            psum += p[c];
        }}
        l = l * keep + psum;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {{
            if (k0 + c < kend) {{
                float2 vv = jt_fs16_ld2(vb + (long long)(k0 + c) * vss);
                acc.x = fmaf(p[c], vv.x, acc.x);
                acc.y = fmaf(p[c], vv.y, acc.y);
            }}
        }}
    }}
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    *reinterpret_cast<__half2*>(O + {out_offset} + lane * 2) = __floats2half2_rn(acc.x * inv, acc.y * inv);
}}
}} // namespace jittor
"""


def _prepare_mask_4d(attn_mask, b, h, lq, lk, allow_fp16=False):
    """Return ``(mask_kind, mask_var, strides_4d)`` or ``None`` if unsupported."""
    if attn_mask is None:
        return 0, None, (0, 0, 0, 0)
    if not isinstance(attn_mask, jt.Var) or attn_mask.ndim > 4 or attn_mask.ndim == 0:
        return None
    md = dtype_name(attn_mask.dtype)
    if md == "bool":
        kind = 1
    elif md == "float32":
        kind = 2
    elif allow_fp16 and md == "float16":
        kind = 3
    else:
        return None
    m = attn_mask.contiguous().stop_grad()
    shape = (1,) * (4 - m.ndim) + tuple(int(s) for s in m.shape)
    target = (b, h, lq, lk)
    if any(s not in (1, t) for s, t in zip(shape, target)):
        return None
    sb = shape[1] * shape[2] * shape[3]
    sh = shape[2] * shape[3]
    sq = shape[3]
    sk = 1
    strides = (
        0 if shape[0] == 1 else sb,
        0 if shape[1] == 1 else sh,
        0 if shape[2] == 1 else sq,
        0 if shape[3] == 1 else sk,
    )
    return kind, m, strides


_SDPA_MAX_SEQ = 1 << 20
_SDPA_LOG2E = 1.4426950408889634
_SDPA_F32_MAX = 3.4028234663852886e38


def _fp32_splitkv_eligible(d, b, h, lq, lk, is_causal, attn_mask, scale_nonpos, min_arch):
    return (
        d == 64
        and not scale_nonpos
        and attn_mask is None
        and not is_causal
        and lq <= 32
        and lk >= 256
        and lq <= _SDPA_MAX_SEQ
        and lk <= _SDPA_MAX_SEQ
        and b * h < 32
        and min_arch >= 80
    )


def _fast_encoder_attention_supports(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=None, enable_gqa=False, **kwargs):
    del kwargs
    if float(dropout_p or 0.0) != 0.0 or enable_gqa:
        return False
    scale_nonpos = False
    if scale is not None:
        sf = float(scale)
        if not _math.isfinite(sf) or abs(sf) * _SDPA_LOG2E > _SDPA_F32_MAX:
            return False
        scale_nonpos = (sf <= 0.0)
        if scale_nonpos and attn_mask is not None:
            return False
    if not all(isinstance(x, jt.Var) and x.ndim == 4 for x in (query, key, value)):
        return False
    from jittor._core.flags import _output_requires_grad
    if _output_requires_grad(query, key, value, attn_mask):
        return False
    qd = dtype_name(query.dtype)
    if qd not in ("float32", "float16") or dtype_name(key.dtype) != qd or dtype_name(value.dtype) != qd:
        return False
    b, h, lq, d = (int(s) for s in query.shape)
    kb, kh, lk, kd = (int(s) for s in key.shape)
    vb, vh, lv, vd = (int(s) for s in value.shape)
    if d not in (64, 128) or kd != d or vd != d or kb != b or vb != b or kh != h or vh != h or lv != lk:
        return False
    if b <= 0 or h <= 0 or lq <= 0 or lk <= 0 or lq > _SDPA_MAX_SEQ or lk > _SDPA_MAX_SEQ:
        return False
    min_arch = _cuda_min_arch()
    amp_active = bool(jt.flags.amp_reg)
    if qd == "float16":
        if min_arch < 80:
            return False
        if d == 64 and not scale_nonpos and lq <= 32 and lk <= 32 and b * h >= 8:
            if attn_mask is not None:
                if not isinstance(attn_mask, jt.Var) or attn_mask.ndim == 0 or attn_mask.ndim > 4:
                    return False
                if dtype_name(attn_mask.dtype) not in ("bool", "float32", "float16"):
                    return False
            return True
        if attn_mask is not None:
            return False
        if lq >= 64 and lk >= 64:
            if not amp_active and min_arch < 90:
                return True
            # Legacy D=64 domain (Hopper low-BH/RoPE, or active AMP where unified slot declines):
            if d == 64 and not scale_nonpos:
                if b * h * ((lq + 63) // 64) < 32:
                    return True
                if not query.is_finished and not key.is_finished:
                    if (_peel_prefix_interleaved_rope_4d(query) is not None
                            and _peel_prefix_interleaved_rope_4d(key) is not None):
                        return True
                if min_arch < 90 and lq >= 256 and lk >= 256:
                    return True
        return False
    # float32:
    # 1) Split-KV for low-query / long-key cross-attention (e.g. Whisper decoder Lq=16, Lk=1500)
    if _fp32_splitkv_eligible(d, b, h, lq, lk, is_causal, attn_mask, scale_nonpos, min_arch):
        return True
    # 2) Precompiled register-tiled FlashAttention for medium/long encoder attention
    #    (e.g. RoBERTa S=512, Whisper encoder S=1500, OpInfo 128x128).
    if lq * lk >= 16384:
        if attn_mask is not None:
            if d != 64 or min_arch < 80:
                return False
            if not isinstance(attn_mask, jt.Var) or attn_mask.ndim == 0 or attn_mask.ndim > 4:
                return False
            if dtype_name(attn_mask.dtype) not in ("bool", "float32"):
                return False
            return True
        if amp_active and (d != 64 or scale_nonpos or min_arch < 80):
            return False
        return True
    return False


def _fast_encoder_attention_cuda(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=None, enable_gqa=False, **kwargs):
    if not _fast_encoder_attention_supports(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs):
        return None
    b, h, lq, d = (int(s) for s in query.shape)
    lk = int(key.shape[2])
    qd = dtype_name(query.dtype)
    scale_val = (1.0 / (d ** 0.5)) if scale is None else float(scale)
    scale_log2e = scale_val * 1.4426950408889634

    def _seq_major_out_flag(q_var, v_var):
        if h <= 1 or lq <= 1:
            return False
        qs_ = q_var._storage_strides()
        if qs_[1] == d and qs_[2] >= h * d:
            return True
        if lq == lk:
            vs_ = v_var._storage_strides()
            if vs_[1] == d and vs_[2] >= h * d:
                return True
        return False

    def _unwrap_pending_contig_4d(t):
        if not t.is_finished and t._is_pending_contiguous():
            ins = t._inputs()
            view = ins[0] if ins else None
            while isinstance(view, jt.Var) and not view.is_finished and view._producer_name() == "clone":
                vins = view._inputs()
                view = vins[0] if vins else None
            if (isinstance(view, jt.Var) and view.ndim == 4
                    and view.shape == t.shape and view.dtype == t.dtype
                    and _same_cuda_placement(view, t)):
                vs_ = view._storage_strides()
                if vs_[-1] == 1 and all(s >= 0 for s in vs_):
                    return view
        return t

    splitkv_ok = (
        qd == "float32"
        and _fp32_splitkv_eligible(
            d, b, h, lq, lk, is_causal, attn_mask, scale_val <= 0.0, _cuda_min_arch()
        )
    )
    if attn_mask is None:
        if qd == "float32" and not splitkv_ok:
            q_in = query if query.is_finished else _unwrap_pending_contig_4d(query)
            k_in = key if key.is_finished else _unwrap_pending_contig_4d(key)
            v_in = value if value.is_finished else _unwrap_pending_contig_4d(value)
            out = _BACKEND_SDPA(q_in, k_in, v_in, bool(is_causal), _seq_major_out_flag(q_in, v_in), scale)
            if out is not None:
                return out
            # Legacy jt_fp32_tiled_attn_d64 only supports D==64, scale>0, SM80+.
            if d != 64 or scale_val <= 0.0 or _cuda_min_arch() < 80:
                return None
        elif qd == "float16" and lq >= 64 and lk >= 64:
            # Check pending interleaved RoPE fusion for d==64 before unified SDPA.
            has_pending_rope = (
                d == 64 and scale_val > 0.0
                and not query.is_finished and not key.is_finished
                and _peel_prefix_interleaved_rope_4d(query) is not None
                and _peel_prefix_interleaved_rope_4d(key) is not None
            )
            if not has_pending_rope:
                q_in = query if query.is_finished else _unwrap_pending_contig_4d(query)
                k_in = key if key.is_finished else _unwrap_pending_contig_4d(key)
                v_in = value if value.is_finished else _unwrap_pending_contig_4d(value)
                out = _BACKEND_SDPA(q_in, k_in, v_in, bool(is_causal), _seq_major_out_flag(q_in, v_in), scale)
                if out is not None:
                    return out
                # Legacy FP16 jt.code only supports D==64, scale>0, and (low-BH or lq,lk>=256 on SM80-89).
                low_bh = b * h * ((lq + 63) // 64) < 32
                if d != 64 or scale_val <= 0.0 or (not low_bh and (lq < 256 or lk < 256 or _cuda_min_arch() >= 90)):
                    return None

    if qd == "float16" and attn_mask is None and lq >= 64 and lk >= 64:
        q_rope = _peel_prefix_interleaved_rope_4d(query)
        k_rope = _peel_prefix_interleaved_rope_4d(key)
        use_rope = False
        if q_rope is not None and k_rope is not None:
            q_base, q_npt, q_cos, q_sin, q_cs_dt = q_rope
            k_base, k_npt, k_cos, k_sin, k_cs_dt = k_rope
            if (q_npt == k_npt and q_cs_dt == k_cs_dt
                    and q_cos[0].var_ptr == k_cos[0].var_ptr
                    and q_cos[1] == k_cos[1] and q_cos[2] == k_cos[2]
                    and q_sin[0].var_ptr == k_sin[0].var_ptr
                    and q_sin[1] == k_sin[1] and q_sin[2] == k_sin[2]):
                use_rope = True
        low_bh = b * h * ((lq + 63) // 64) < 32
        if use_rope or low_bh:
            if use_rope:
                (qr, qs, qo) = q_base
                (kr, ks, ko) = k_base
                v_lay = _unwrap_dense_storage_layout_4d(value)
                if v_lay is None:
                    vc = value.contiguous().stop_grad()
                    v_lay = (vc, tuple(int(s) for s in vc._storage_strides()), 0)
                (vr, vs, vo) = v_lay
                (cr, cs, co) = q_cos
                (sr, ss, so) = q_sin
                npt = q_npt
                cs_fp32 = (q_cs_dt == "float32")
            else:
                layouts = []
                for t in (query, key, value):
                    lay = _unwrap_dense_storage_layout_4d(t)
                    if lay is None:
                        tc = t.contiguous().stop_grad()
                        lay = (tc, tuple(int(s) for s in tc._storage_strides()), 0)
                    layouts.append(lay)
                (qr, qs, qo), (kr, ks, ko), (vr, vs, vo) = layouts
                cs_fp32 = False
            for r in (qr, kr, vr):
                r.__dict__.pop("_jt_packed_4d_views", None)
            seq_major_out = (
                h > 1 and lq > 1
                and ((qs[1] == d and qs[2] >= h * d)
                     or (lq == lk and vs[1] == d and vs[2] >= h * d))
            )
            out_shape = (b, lq, h, d) if seq_major_out else (b, h, lq, d)
            check_lays = [(qr, qs, qo), (kr, ks, ko), (vr, vs, vo)]
            if use_rope and not cs_fp32:
                check_lays.extend([(cr, cs, co), (sr, ss, so)])
            aligned_fast = (
                max(int(root.numel()) for root, _, _ in check_lays) < (1 << 30)
                and (not (use_rope and cs_fp32) or max(int(cr.numel()), int(sr.numel())) < (1 << 30))
                and all(
                    (int(root._storage_offset()) % 8 == 0
                     and off % 8 == 0 and st[0] % 8 == 0 and st[1] % 8 == 0 and st[2] % 8 == 0)
                    for root, st, off in check_lays
                )
            )
            prescale_q = (0.05 <= abs(scale_log2e) <= 2.0)
            suffix = "" if aligned_fast else "LL"
            bm = 64
            threads = 128
            header = _fp16_lowbh_mma_fa2_d64_header(
                bool(is_causal), seq_major_out, fused_rope=use_rope, cs_fp32=cs_fp32,
                aligned_fast=aligned_fast, prescale_q=prescale_q, bm=bm)
            inputs = [qr, kr, vr, cr, sr] if use_rope else [qr, kr, vr]
            rope_args = (
                f", in3_p + {co}, {cs[0]}{suffix}, {cs[1]}{suffix}, {cs[2]}{suffix}, "
                f"in4_p + {so}, {ss[0]}{suffix}, {ss[1]}{suffix}, {ss[2]}{suffix}, {npt}"
                if use_rope else ""
            )
            src = (
                f"jittor::jt_fp16_lowbh_mma_fa2_d64<<<dim3({(lq + bm - 1) // bm}, {b * h}), {threads}>>>("
                f"in0_p + {qo}, {qs[0]}{suffix}, {qs[1]}{suffix}, {qs[2]}{suffix}, "
                f"in1_p + {ko}, {ks[0]}{suffix}, {ks[1]}{suffix}, {ks[2]}{suffix}, "
                f"in2_p + {vo}, {vs[0]}{suffix}, {vs[1]}{suffix}, {vs[2]}{suffix}, "
                f"out0_p, {h}, {lq}, {lk}, {scale_log2e!r}f{rope_args});\n"
                f"CHECK(cudaGetLastError() == cudaSuccess);\n"
            )
            out = jt.code(out_shape, "float16", inputs, cuda_header=header, cuda_src=src).stop_grad()
            return out._storage_permute((0, 2, 1, 3)) if seq_major_out else out

    # Resolve zero-copy dense backing storage for Q, K, V (handles PackedLinears,
    # BSHD views, and pending `.transpose(1, 2).contiguous()` copies!)
    layouts = []
    for t in (query, key, value):
        lay = _unwrap_dense_storage_layout_4d(t)
        if lay is None:
            tc = t.contiguous().stop_grad()
            lay = (tc, tuple(int(s) for s in tc._storage_strides()), 0)
        layouts.append(lay)
    (qr, qs, qo), (kr, ks, ko), (vr, vs, vo) = layouts
    for r in (qr, kr, vr):
        r.__dict__.pop("_jt_packed_4d_views", None)
    seq_major_out = (
        h > 1 and lq > 1
        and ((qs[1] == d and qs[2] >= h * d)
             or (lq == lk and vs[1] == d and vs[2] >= h * d))
    )
    out_shape = (b, lq, h, d) if seq_major_out else (b, h, lq, d)

    if qd == "float16":
        if b * h > 65535:
            return None
        if lq <= 32 and lk <= 32:
            mask_info = _prepare_mask_4d(attn_mask, b, h, lq, lk, allow_fp16=True)
            if mask_info is None:
                return None
            mask_kind, mask_var, mstrides = mask_info
            header = _fp16_short_d64_header(bool(is_causal), seq_major_out, mask_kind=mask_kind)
            inputs = [qr, kr, vr] if mask_var is None else [qr, kr, vr, mask_var]
            mask_launch = "" if mask_var is None else (
                f", in3_p, {mstrides[0]}LL, {mstrides[1]}LL, {mstrides[2]}LL, {mstrides[3]}LL"
            )
            short_scale = scale_val if mask_kind in (2, 3) else scale_log2e
            src = (
                f"jittor::jt_fp16_short_d64<<<dim3({(lq + 3) // 4}, {b * h}), 128>>>("
                f"in0_p + {qo}, {qs[0]}LL, {qs[1]}LL, {qs[2]}LL, "
                f"in1_p + {ko}, {ks[0]}LL, {ks[1]}LL, {ks[2]}LL, "
                f"in2_p + {vo}, {vs[0]}LL, {vs[1]}LL, {vs[2]}LL, "
                f"out0_p, {h}, {lq}, {lk}, {short_scale!r}f{mask_launch});\n"
                f"CHECK(cudaGetLastError() == cudaSuccess);\n"
            )
            out = jt.code(out_shape, "float16", inputs, cuda_header=header, cuda_src=src).stop_grad()
            return out._storage_permute((0, 2, 1, 3)) if seq_major_out else out
        aligned_qkv = (
            max(int(qr.numel()), int(kr.numel()), int(vr.numel())) < (1 << 30)
            and all(
                (int(root._storage_offset()) % 8 == 0
                 and off % 8 == 0 and st[0] % 8 == 0 and st[1] % 8 == 0 and st[2] % 8 == 0)
                for root, st, off in layouts
            )
        )
        prescale_q = (0.05 <= abs(scale_log2e) <= 2.0)
        suffix = "" if aligned_qkv else "LL"
        header = _fp16_mma_fa2_header(
            bool(is_causal), seq_major_out, aligned_qkv=aligned_qkv, prescale_q=prescale_q)
        src = (
            f"cudaFuncSetAttribute(jittor::jt_fp16_mma_fa2_d64, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
            f"cudaFuncSetAttribute(jittor::jt_fp16_mma_fa2_d64, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);\n"
            f"jittor::jt_fp16_mma_fa2_d64<<<dim3({(lq + 127) // 128}, {b * h}), 256, 32768>>>("
            f"in0_p + {qo}, {qs[0]}{suffix}, {qs[1]}{suffix}, {qs[2]}{suffix}, "
            f"in1_p + {ko}, {ks[0]}{suffix}, {ks[1]}{suffix}, {ks[2]}{suffix}, "
            f"in2_p + {vo}, {vs[0]}{suffix}, {vs[1]}{suffix}, {vs[2]}{suffix}, "
            f"out0_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
            f"CHECK(cudaGetLastError() == cudaSuccess);\n"
        )
        out = jt.code(out_shape, "float16", [qr, kr, vr], cuda_header=header, cuda_src=src).stop_grad()
        return out._storage_permute((0, 2, 1, 3)) if seq_major_out else out

    # float32 Split-KV path
    if splitkv_ok:
        warps = max(1, (lq + 3) // 4)
        n_splits = min(24, max(4, (lk + 63) // 64))
        header = _fp32_splitkv_header(warps, seq_major_out)
        src = (
            f"jittor::jt_fp32_splitkv_partial_d64<<<dim3({n_splits}, {b * h}), {warps * 32}>>>("
            f"in0_p + {qo}, {qs[0]}LL, {qs[1]}LL, {qs[2]}LL, "
            f"in1_p + {ko}, {ks[0]}LL, {ks[1]}LL, {ks[2]}LL, "
            f"in2_p + {vo}, {vs[0]}LL, {vs[1]}LL, {vs[2]}LL, "
            f"out1_p, out2_p, out3_p, {h}, {lq}, {lk}, {n_splits}, {scale_log2e!r}f);\n"
            f"jittor::jt_fp32_splitkv_combine_d64<<<dim3({lq}, {b * h}), 64>>>("
            f"out1_p, out2_p, out3_p, out0_p, {h}, {lq}, {n_splits});\n"
            f"CHECK(cudaGetLastError() == cudaSuccess);\n"
        )
        out, _, _, _ = jt.code(
            [out_shape, (b * h, n_splits, lq, d), (b * h, n_splits, lq), (b * h, n_splits, lq)],
            ["float32", "float32", "float32", "float32"],
            [qr, kr, vr],
            cuda_header=header,
            cuda_src=src,
        )
        out = out.stop_grad()
        return out.transpose((0, 2, 1, 3)) if seq_major_out else out

    # float32 Register-Tiled FlashAttention path
    if max(int(qr.numel()), int(kr.numel()), int(vr.numel())) >= (1 << 30):
        return None
    mask_info = _prepare_mask_4d(attn_mask, b, h, lq, lk)
    if mask_info is None:
        return None
    mask_kind, mask_var, mstrides = mask_info
    if mask_var is not None and int(mask_var.numel()) >= (1 << 30):
        return None
    aligned_qkv = all(
        (int(root._storage_offset()) % 4 == 0
         and off % 4 == 0 and st[0] % 4 == 0 and st[1] % 4 == 0 and st[2] % 4 == 0)
        for root, st, off in layouts
    )
    header = _fp32_tiled_header(mask_kind, bool(is_causal), seq_major_out, aligned_qkv=aligned_qkv)
    inputs = [qr, kr, vr] if mask_var is None else [qr, kr, vr, mask_var]
    mask_launch = "" if mask_var is None else (
        f", in3_p, {mstrides[0]}, {mstrides[1]}, {mstrides[2]}, {mstrides[3]}"
    )
    tiled_scale = scale_val if mask_kind == 2 else scale_log2e
    src = (
        f"jittor::jt_fp32_tiled_attn_d64<<<dim3({(lq + 63) // 64}, {b * h}), 128>>>("
        f"in0_p + {qo}, {qs[0]}, {qs[1]}, {qs[2]}, "
        f"in1_p + {ko}, {ks[0]}, {ks[1]}, {ks[2]}, "
        f"in2_p + {vo}, {vs[0]}, {vs[1]}, {vs[2]}, "
        f"out0_p, {h}, {lq}, {lk}, {tiled_scale!r}f{mask_launch});\n"
        f"CHECK(cudaGetLastError() == cudaSuccess);\n"
    )
    out = jt.code(out_shape, "float32", inputs, cuda_header=header, cuda_src=src).stop_grad()
    return out.transpose((0, 2, 1, 3)) if seq_major_out else out




