"""Lower a bounded pending score expression directly into a HIP row softmax.

Only pure, known producers are inlined. Unrecognized nodes, already executed
values and control-dependent producers remain ordinary graph inputs. The
matcher never evaluates a device value or reassociates score arithmetic.
"""
from functools import lru_cache
from math import isnan, prod

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.step_capture import _remember_pure_code
from .core.axis_gather import pending_axis
from .softmax import _Softmax, _HEADER, softmax as _ordinary_softmax

_DYNAMIC_HEADER = _HEADER + r'''
template<int NRows, int NIn, int MaxRank>
struct HipFusedSoftmaxMeta {
    unsigned odim[NRows];
    unsigned odiv[NRows];
    long long st[NIn][MaxRank];
};
'''
_FLOATS = ('float32', 'float16', 'bfloat16')

_FLOAT_OPERANDS = _FLOATS + ('int32', 'int64')
_ARITHMETIC = {'binary.add': '+', 'binary.subtract': '-',
               'binary.multiply': '*', 'binary.divide': '/'}
_TYPES = dict(float32='float', float16='float16', bfloat16='bfloat16',
              bool='bool', int32='int32', int64='int64')


def _strides(shape):
    return tuple(prod(shape[d + 1:]) for d in range(len(shape)))


def _offset(coords, strides):
    parts = [c if s == 1 else f'({c})*{s}LL' for c, s in zip(coords, strides) if c != '0' and s]
    return '(' + ' + '.join(parts) + ')' if parts else '0'


def _coords(linear, shape):
    return tuple('0' if n == 1 else f'(({linear})/{s}u%{n}u)'
                 for n, s in zip(shape, _strides(shape)))


def _reshape_coords(coords, shape, target):
    # Preserve the common suffix explicitly, e.g. [B,H,Q,K] -> [B*H,Q,K].
    # This keeps row base addresses independent of the lane in that case.
    suffix = 0
    while suffix < min(len(shape), len(target)) and shape[-1-suffix] == target[-1-suffix]:
        suffix += 1
    end = len(shape) - suffix
    prefix = target[:len(target) - suffix]
    linear = _offset(coords[:end], _strides(shape[:end]))
    return _coords(linear, prefix) + coords[end:]


def _literal(value):
    if isnan(value):
        return 'NAN'
    if value == float('inf'):
        return 'INFINITY'
    if value == -float('inf'):
        return '(-INFINITY)'
    return float(value).hex() + 'f'


class _Scores:
    def __init__(self, shape, dynamic=False):
        self.shape = shape
        self.dynamic = dynamic
        self.inputs = []
        self.input_ids = {}
        self.leaf_ranks = []
        self.lines = []
        self.work = 0
        self.indexed = False
        self.transposed_gather = None
        self.valid = True

    def _leaf(self, value, coords):
        index = self.input_ids.get(value.id)
        if index is None:
            index = self.input_ids[value.id] = len(self.inputs)
            self.inputs.append(value)
            self.leaf_ranks.append(len(value.shape))
        if self.dynamic:
            parts = [f'({c})*meta.st[{index}][{d}]' for d, c in enumerate(coords) if c != '0']
            offset = '(' + ' + '.join(parts) + ')' if parts else '0'
            return f'p{index}[{offset}]'
        # CodeOp packs arbitrary strided operands. Pending views recognized
        # below route directly to their base and avoid that extra copy.
        return f'p{index}[{_offset(coords, _strides(tuple(value.shape)))}]'

    def emit(self, value, coords, depth=0):
        shape = tuple(value.shape)
        dt = dtype_name(value.dtype)
        if any(s <= 0 for s in shape) or len(shape) != len(coords):
            self.valid = False
            return '0'
        if depth >= 12 or self.work >= 12 or value.is_finished:
            return self._leaf(value, coords)
        op = value._producer_op()
        if ((dt in _FLOATS or dt == 'int32') and
                (value.numel() == 1 or op == 'broadcast_to')):
            literal = jt.core._pending_host_scalar(value)
            if literal is not None:
                if dt == 'int32':
                    return f'int32({int(literal)}LL)'
                return f'{_TYPES[dt]}({_literal(literal)})'
        if op not in _ARITHMETIC and op not in (
                'ternary', 'reshape', 'clone', 'contiguous', 'transpose', 'broadcast_to',
                'strided_view', 'getitem', 'unary.cast', 'unary.logical_not', 'unary.sqrt'):
            return self._leaf(value, coords)
        args = value._inputs()

        def emit(v, at=coords):
            return self.emit(v, at, depth + 1)

        if op in ('clone', 'contiguous') and len(args) == 1 and shape == tuple(args[0].shape):
            return emit(args[0])
        if op == 'reshape' and len(args) == 1:
            if self.dynamic:
                self.valid = False
                return '0'
            return emit(args[0], _reshape_coords(coords, shape, tuple(args[0].shape)))
        if op == 'transpose' and len(args) == 1:
            axes = tuple(value._producer_transpose_axes())
            if sorted(axes) == list(range(len(shape))):
                return emit(args[0], tuple(coords[axes.index(i)] for i in range(len(shape))))
        if op == 'broadcast_to' and len(args) == 1:
            source = args[0]
            src = tuple(source.shape)
            if source.numel() == 1:
                return emit(source, ('0',) * len(src))
            pad = len(shape) - len(src)
            if pad >= 0 and all(a == b or a == 1 for a, b in zip(src, shape[pad:])):
                # Explicit broadcasts can insert dimensions anywhere. Prove
                # this one is right-aligned with its actual storage mapping.
                strides = (0,) * pad + tuple(s if n != 1 else 0 for n, s in
                                             zip(src, source._storage_strides()))
                if all(n == 1 or a == b for n, a, b in zip(shape, strides, value._storage_strides())):
                    if self.dynamic:
                        return emit(source, coords[pad:])
                    return emit(source, tuple(c if n != 1 else '0' for c, n in zip(coords[pad:], src)))
        if (op in ('strided_view', 'getitem') and len(args) == 1
                and value._producer_is_view() and args[0]._storage_is_contiguous()):
            if self.dynamic:
                self.valid = False
                return '0'
            source = args[0]
            # A pending view into a dense logical input can be addressed by
            # its physical index in that input (including transposes/slices).
            strides = tuple(value._storage_strides())
            start = value._storage_offset() - source._storage_offset()
            if (value.dtype == source.dtype and start >= 0 and all(s >= 0 for s in strides)
                    and source.numel() <= 2147483647
                    and start + sum((n-1)*s for n, s in zip(shape, strides)) < source.numel()):
                linear = _offset(coords, strides)
                if start:
                    linear = f'({linear}+{start})'
                return emit(source, _coords(f'unsigned({linear})', tuple(source.shape)))

        expr = None
        if op in _ARITHMETIC and dt in _FLOATS and len(args) == 2 and all(
                dtype_name(a.dtype) in _FLOAT_OPERANDS and tuple(a.shape) == shape for a in args):
            self.work += 1
            cast = _TYPES[dt]
            a, b = map(emit, args)
            expr = f'{cast}({cast}({a}) {_ARITHMETIC[op]} {cast}({b}))'
        elif op == 'ternary' and dt in _FLOATS and len(args) == 3 and all(
                tuple(a.shape) == shape for a in args) and all(dtype_name(a.dtype) in _TYPES for a in args):
            self.work += 1
            cond, a, b = map(emit, args)
            expr = f'({cond} ? {_TYPES[dt]}({a}) : {_TYPES[dt]}({b}))'
        elif op == 'unary.sqrt' and dt == 'float32' and value.numel() == 1 and len(args) == 1:
            expr = f'sqrtf(float({emit(args[0])}))'
        elif op == 'unary.logical_not' and len(args) == 1 and dtype_name(args[0].dtype) in _TYPES:
            expr = f'(!{emit(args[0])})'
        elif op == 'unary.cast' and len(args) == 1 and dt in _TYPES and dtype_name(args[0].dtype) in _TYPES:
            self.work += int(value.numel() > 1)
            expr = f'{_TYPES[dt]}({emit(args[0])})'
        elif op == 'getitem':
            if self.dynamic:
                self.valid = False
                return '0'
            axis = pending_axis(value, args)
            if axis is not None:
                self.work += 1
                self.indexed = True
                src, index = args
                start = len(self.lines)
                key = self._temp(f'bounded_index(int64({emit(index)}), {src.shape[axis]}, {axis}, fault)')
                expr = self._leaf(src, coords[:axis] + (key,) + coords[axis+1:])
                query_axis = len(self.shape) - 2
                if (self.transposed_gather is None and dtype_name(src.dtype) in _FLOATS
                        and axis == len(shape) - 1
                        and len(shape) >= 2 and coords[-2:] == ('col', f'r{query_axis}')
                        and self.shape[-2] >= 16 and 256 <= self.shape[-1] <= 1024):
                    # A transposed gather sends adjacent lanes to different
                    # source rows. Stage this one read with adjacent queries
                    # (source columns) contiguous across lanes, then consume
                    # the tile in softmax row order. Bounds checks still run
                    # for every entry, including masked-out scores.
                    self.transposed_gather = tuple(self.lines[start:]), expr
                    del self.lines[start:]
                    expr = 'staged[local_row][col]'
        return self._leaf(value, coords) if expr is None else self._temp(expr)

    def _temp(self, expr):
        name = f'v{len(self.lines)}'
        self.lines.append(f'const auto {name} = {expr};')
        return name


def supported(x, log=False, zero_all_neg_inf=False, dim=-1):
    return (isinstance(x, jt.Var) and dtype_name(x.dtype) in _FLOATS
            and not log and not jt.flags.amp_reg and not x.is_finished and x.ndim >= 2
            and dim in (-1, x.ndim - 1) and 32 <= x.shape[-1] <= 2048
            and (1 << 16) <= x.numel() <= 2147483647
            and x._producer_op() in (*_ARITHMETIC, 'ternary', 'unary.cast', 'reshape'))


@lru_cache(maxsize=128)
def _source(shape, lines, expression, ninputs, indexed, transposed_gather, zero):
    width = shape[-1]
    args = ', '.join(f'in{i}_type const* p{i}' for i in range(ninputs))
    pointers = ', '.join(f'in{i}_p' for i in range(ninputs))
    fault_arg = ', IndexFault* fault' if indexed else ''
    fault = ', device_index_fault()' if indexed else ''
    rows = prod(shape[:-1])
    prefix = '\n'.join(f'const unsigned r{i} = {coord};'
                       for i, coord in enumerate(_coords('row', shape[:-1])))
    body = '\n            '.join(lines)
    if transposed_gather is None:
        blocks = (rows + 3) // 4  # Conservatively overlaunch on wave32.
        setup = f'''
    const unsigned rows_per_block = 256 / group;
    for (unsigned row = blockIdx.x * rows_per_block + threadIdx.x / group;
         row < {rows}u; row += gridDim.x * rows_per_block) {{
'''
        loop = ''
        end = '}'
    else:
        staged_lines, staged_value = transposed_gather
        staged_body = '\n        '.join(staged_lines)
        queries = shape[-2]
        tiles = (queries + 7) // 8
        blocks = rows // queries * tiles
        setup = f'''
    constexpr unsigned queries = {queries};
    constexpr unsigned tiles = {tiles};
    constexpr unsigned tile_rows = 8;
    // Pad to distribute the transposed writes across the 32 LDS banks.
    __shared__ float staged[tile_rows][(width + 31) / 32 * 32 + 4];
    for (unsigned blk = blockIdx.x; blk < {blocks}u; blk += gridDim.x) {{
    const unsigned batch = blk / tiles;
    const unsigned start = blk % tiles * tile_rows;
    const unsigned row_base = batch * queries + start;
    for (unsigned item = threadIdx.x; item < width * tile_rows; item += 256) {{
        const unsigned local = item % tile_rows, col = item / tile_rows;
        if (start + local >= queries) continue;
        const unsigned row = row_base + local;
        {prefix}
        {staged_body}
        staged[local][col] = float({staged_value});
    }}
    __syncthreads();
'''
        loop = '''
    for (unsigned local_row = threadIdx.x / group; local_row < tile_rows;
         local_row += 256 / group) {
        if (start + local_row >= queries) break;
        const unsigned row = row_base + local_row;
'''
        end = '}\n    __syncthreads();\n    }'
    launch_blocks = max(1, min(blocks, 65535))
    return f'''
__global__ __launch_bounds__(256) static void hip_fused_row_softmax(
        {args}, out0_type* output{fault_arg}) {{
    #pragma clang fp contract(off)
    constexpr unsigned width = {width};
    constexpr unsigned max_items = (width + 31) / 32;
    const unsigned group = warpSize;
    const unsigned lane = threadIdx.x % group;
    const unsigned items = (width + group - 1) / group;
{setup}
{loop}
    {prefix}
    float values[max_items], maximum = -INFINITY;
    #pragma unroll
    for (unsigned i = 0; i < max_items; ++i) {{
        if (i < items) {{
            const unsigned col = lane + i * group;
            float v = -INFINITY;
            if (col < width) {{
                {body}
                v = float({expression});
            }}
            values[i] = v;
            maximum = fmaxf(maximum, v);
        }}
    }}
    maximum = hip_softmax_shift(__shfl(hip_softmax_group_max(maximum, group), 0, group), {int(zero)});
    float sum = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < max_items; ++i) {{
        if (i < items) {{
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }}
    }}
    const float inverse = hip_softmax_inverse(__shfl(hip_softmax_group_sum(sum, group), 0, group), {int(zero)});
    #pragma unroll
    for (unsigned i = 0; i < max_items; ++i) {{
        if (i < items) {{
            const unsigned col = lane + i * group;
            if (col < width) output[uint64_t(row) * width + col] = out0_type(values[i] * inverse);
        }}
    }}
    {end}
    return;
}}
hip_fused_row_softmax<<<{launch_blocks}, 256>>>({pointers}, out0_p{fault});
CHECK(hipGetLastError() == hipSuccess);
'''


@lru_cache(maxsize=128)
def _dynamic_source(ndim, max_items, leaf_ranks, lines, expression, zero):
    ninputs = len(leaf_ranks)
    max_rank = max(1, max(leaf_ranks))
    meta_t = f'HipFusedSoftmaxMeta<{ndim - 1}, {ninputs}, {max_rank}>'
    args = ', '.join(f'in{i}_type const* p{i}' for i in range(ninputs))
    pointers = ', '.join(f'in{i}_p' for i in range(ninputs))
    meta_init = [f'''{{
    unsigned div = 1u;
    for (int d = {ndim - 2}; d >= 0; --d) {{
        unsigned dim = (unsigned)out0->shape[d];
        meta.odim[d] = dim;
        meta.odiv[d] = div;
        div *= dim;
    }}
}}''']
    for i, rank in enumerate(leaf_ranks):
        if rank > 0:
            meta_init.append(f'''{{
    long long acc = 1LL;
    for (int d = {rank - 1}; d >= 0; --d) {{
        long long dim = in{i}->shape[d];
        meta.st[{i}][d] = (dim == 1LL) ? 0LL : acc;
        acc *= dim;
    }}
}}''')
    prefix = '\n    '.join(
        f'const unsigned r{d} = (row / meta.odiv[{d}]) % meta.odim[{d}];'
        for d in range(ndim - 1))
    body = '\n            '.join(lines)
    meta_setup = '\n'.join(meta_init)
    return f'''
__global__ __launch_bounds__(256) static void hip_fused_row_softmax(
        {args}, out0_type* output, unsigned width, unsigned rows, {meta_t} meta) {{
    #pragma clang fp contract(off)
    constexpr unsigned max_items = {max_items};
    const unsigned group = warpSize;
    const unsigned lane = threadIdx.x % group;
    const unsigned items = (width + group - 1) / group;
    const unsigned rows_per_block = 256 / group;
    for (unsigned row = blockIdx.x * rows_per_block + threadIdx.x / group;
         row < rows; row += gridDim.x * rows_per_block) {{
    {prefix}
    float values[max_items], maximum = -INFINITY;
    #pragma unroll
    for (unsigned i = 0; i < max_items; ++i) {{
        if (i < items) {{
            const unsigned col = lane + i * group;
            float v = -INFINITY;
            if (col < width) {{
                {body}
                v = float({expression});
            }}
            values[i] = v;
            maximum = fmaxf(maximum, v);
        }}
    }}
    maximum = hip_softmax_shift(__shfl(hip_softmax_group_max(maximum, group), 0, group), {int(zero)});
    float sum = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < max_items; ++i) {{
        if (i < items) {{
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }}
    }}
    const float inverse = hip_softmax_inverse(__shfl(hip_softmax_group_sum(sum, group), 0, group), {int(zero)});
    #pragma unroll
    for (unsigned i = 0; i < max_items; ++i) {{
        if (i < items) {{
            const unsigned col = lane + i * group;
            if (col < width) output[uint64_t(row) * width + col] = out0_type(values[i] * inverse);
        }}
    }}
    }}
    return;
}}
const unsigned width = (unsigned)out0->shape[{ndim - 1}];
const unsigned rows = (unsigned)(out0->num / width);
{meta_t} meta{{}};
{meta_setup}
unsigned launch_blocks = (rows + 3u) / 4u;
if (launch_blocks < 1u) launch_blocks = 1u;
if (launch_blocks > 65535u) launch_blocks = 65535u;
hip_fused_row_softmax<<<launch_blocks, 256>>>({pointers}, out0_p, width, rows, meta);
CHECK(hipGetLastError() == hipSuccess);
'''


def _plan(x, zero):
    shape = tuple(x.shape)
    dyn = _Scores(shape, dynamic=True)
    dyn_coords = tuple(f'r{i}' for i in range(len(shape) - 1)) + ('col',)
    dyn_expr = dyn.emit(x, dyn_coords)
    if (dyn.valid and dyn.work and dyn.inputs and len(dyn.inputs) <= 12
            and not any(t.placement_backend not in (-1, 3) or t.device_id not in (-1, x.device_id)
                        for t in dyn.inputs)):
        width = shape[-1]
        bucket = 64
        while bucket < width:
            bucket <<= 1
        max_items = (bucket + 31) // 32
        return (dyn.inputs, False,
                _dynamic_source(len(shape), max_items, tuple(dyn.leaf_ranks),
                                tuple(dyn.lines), dyn_expr, bool(zero)))
    score = _Scores(shape)
    coords = tuple('0' if n == 1 else f'r{i}' for i, n in enumerate(shape[:-1])) + ('col',)
    expr = score.emit(x, coords)
    if not score.valid or not score.work or not score.inputs or len(score.inputs) > 12:
        return None
    # Never let fusion change placement (or erase an implicit device copy).
    if any(t.placement_backend not in (-1, 3) or t.device_id not in (-1, x.device_id)
           for t in score.inputs):
        return None
    return (score.inputs, score.indexed,
            _source(shape, tuple(score.lines), expr, len(score.inputs), score.indexed,
                    score.transposed_gather, bool(zero)))


def _launch(x, plan):
    inputs, indexed, source = plan
    base = _DYNAMIC_HEADER if 'HipFusedSoftmaxMeta' in source else _HEADER
    header = base + ('\n#include "ops/composite/index_bounds.h"\n' if indexed else '')
    return jt.code(x.shape, x.dtype, inputs, cuda_header=header, cuda_src=source, backend='rocm')


class _FusedSoftmax(_Softmax):
    # Keep the ordinary score tensor as the logical tape input, not a device
    # kernel operand. The inherited VJP (and its higher derivatives) therefore
    # composes with the original bias, mask, scale and gather derivatives.
    def __init__(self, plan):
        self.plan = plan

    def execute(self, x, zero_all_neg_inf):
        y = _launch(x, self.plan)
        del self.plan
        self.saved = x, y, zero_all_neg_inf
        return y


def softmax(x, log=False, zero_all_neg_inf=False, dim=-1):
    if supported(x, log=log, zero_all_neg_inf=zero_all_neg_inf, dim=dim):
        plan = _plan(x, zero_all_neg_inf)
        if plan is not None:
            if _output_requires_grad(x):
                return _FusedSoftmax(plan)(x, bool(zero_all_neg_inf))
            return _remember_pure_code(_stop_grad_outputs(_launch(x, plan)))
    return _ordinary_softmax(x, log=log, zero_all_neg_inf=zero_all_neg_inf, dim=dim)
