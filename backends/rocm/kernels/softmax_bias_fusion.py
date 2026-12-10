"""Inference-only softmax of a bounded pending additive/scale expression.

Read compact bias operands instead of materializing the full logits. Shapes
and index arithmetic are specialized in the CodeOp source; tensor values are
always runtime inputs (including scales), so replay never freezes a value.
"""

from functools import lru_cache
from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name


def _dense_strides(shape):
    return tuple(prod(shape[i + 1:]) for i in range(len(shape)))


def _index(index, shape, strides):
    """Map a logical flat index to an affine layout with constant divisors."""
    terms = []
    for size, divisor, stride in zip(shape, _dense_strides(shape), strides):
        if size == 1 or stride == 0:
            continue
        # Merge adjacent dense axes, including across decomposed row axes.
        if terms and terms[-1][1] == size * divisor and terms[-1][2] == size * stride:
            prev_size, _, _ = terms.pop()
            size *= prev_size
        terms.append((size, divisor, stride))
    if terms == [(prod(shape), 1, 1)]:
        return index
    pieces = []
    for size, divisor, stride in terms:
        coord = index if divisor == 1 else f'({index}/{divisor}u)'
        if size * divisor != prod(shape):
            coord = f'({coord}%{size}u)'
        pieces.append(coord if stride == 1 else f'({coord}*{stride}u)')
    return '(' + '+'.join(pieces) + ')' if pieces else '0u'


class _Plan:
    def __init__(self, x):
        self.dtype = dtype_name(x.dtype)
        self.size = x.numel()
        self.inputs = []
        self.indices = []
        self.compact = []
        self.operations = 0

    def visit(self, x, index='idx', depth=0):
        if depth > 12 or len(self.inputs) >= 4 or dtype_name(x.dtype) != self.dtype:
            return None
        shape = tuple(x.shape)
        if len(shape) > 6 or any(s <= 0 for s in shape):
            return None
        op = x._producer_op()
        if op in ('reshape', 'contiguous', 'clone'):
            ins = x._inputs()
            if len(ins) == 1 and ins[0].numel() == x.numel():
                return self.visit(ins[0], index, depth + 1)
        if op == 'getitem' and x._producer_is_view():
            ins = x._inputs()
            if (len(ins) == 1 and not ins[0].is_finished
                    and ins[0]._storage_is_contiguous()
                    and ins[0].numel() <= 2147483647):
                source = ins[0]
                strides = tuple(x._storage_strides())
                offset = x._storage_offset() - source._storage_offset()
                if (offset >= 0 and all(st >= 0 for st in strides)
                        and offset + sum((s - 1) * st for s, st in zip(shape, strides)) < source.numel()):
                    mapped = _index(index, shape, strides)
                    if offset:
                        mapped = f'({mapped}+{offset}u)'
                    return self.visit(source, mapped, depth + 1)
        if op == 'binary.add' or op == 'binary.multiply':
            ins = x._inputs()
            if (len(ins) == 2 and self.operations < 3
                    and all(tuple(t.shape) == shape and dtype_name(t.dtype) == self.dtype for t in ins)):
                if op == 'binary.add' or any(self._scalar(t) for t in ins):
                    self.operations += 1
                    a = self.visit(ins[0], index, depth + 1)
                    b = self.visit(ins[1], index, depth + 1)
                    if a is None or b is None:
                        return None
                    # Do not reassociate bias adds or contract the scale with
                    # an add. Each original narrow arithmetic op rounds once.
                    expr = f'__fadd_rn({a},{b})' if op == 'binary.add' else f'__fmul_rn({a},{b})'
                    return f'float(out0_type({expr}))'
        if op == 'broadcast_to':
            ins = x._inputs()
            if len(ins) == 1:
                source = ins[0]
                if source.numel() == 1:
                    return self.visit(source, '0u', depth + 1)
                # For a storage expand, verify a right-aligned broadcast
                # against the actual descriptor before bypassing the op.
                src_shape = tuple(source.shape)
                if len(src_shape) <= len(shape):
                    sizes = (1,) * (len(shape) - len(src_shape)) + src_shape
                    strides = (0,) * (len(shape) - len(src_shape)) + tuple(source._storage_strides())
                    if (all(s in (1, n) for s, n in zip(sizes, shape))
                            and all(n == 1 or actual == (st if s == n else 0)
                                    for s, n, st, actual in zip(sizes, shape, strides, x._storage_strides()))):
                        mapped = _index(index, shape, tuple(st if s != 1 else 0
                                        for s, st in zip(sizes, _dense_strides(sizes))))
                        return self.visit(source, mapped, depth + 1)
        # Keep unrecognized producers as inputs. For expanded/strided bias
        # leaves copy at most their compact logical footprint, not the
        # expanded logits. Slicing keeps the original dependency edges.
        strides = tuple(x._storage_strides())
        compact_shape = tuple(1 if st == 0 else s for s, st in zip(shape, strides))
        if compact_shape != shape:
            compact_strides = tuple(st if s != 1 else 0
                                    for s, st in zip(compact_shape, _dense_strides(compact_shape)))
            index = _index(index, shape, compact_strides)
        i = len(self.inputs)
        self.inputs.append(x)
        self.compact.append(compact_shape)
        self.indices.append(index)
        return f'v{i}'

    @staticmethod
    def _scalar(x):
        if x.numel() == 1:
            return True
        if all(s == 1 or st == 0 for s, st in zip(x.shape, x._storage_strides())):
            return True
        if x._producer_op() == 'broadcast_to':
            ins = x._inputs()
            return len(ins) == 1 and ins[0].numel() == 1
        return False

    def operands(self):
        values = []
        for x, shape in zip(self.inputs, self.compact):
            if tuple(x.shape) != shape:
                x = x[tuple(slice(0, 1) if s == 1 else slice(None) for s in shape)]
            values.append(x)
        return values


@lru_cache(maxsize=128)
def _source(width, pack, indices, expression, zero):
    kernel, launch = _kernel(width, pack, indices, expression, zero)
    if pack == 1:
        return kernel + launch
    scalar, scalar_launch = _kernel(width, 1, indices, expression, zero)
    addresses = ' | '.join(['reinterpret_cast<uintptr_t>(out0_p)'] + [
        f'reinterpret_cast<uintptr_t>(in{i}_p)' for i, index in enumerate(indices) if index == 'idx'])
    return kernel + scalar + f'''\nif (({addresses}) & ({pack}*sizeof(out0_type)-1)) {{
    {scalar_launch}
}} else {{
    {launch}
}}\n'''


def _geometry(width, pack):
    # Intermediate aligned rows can use a smaller block without increasing
    # the number of live packs. Wide rows bound register pressure instead.
    if width <= 256:
        return 256, 32
    if pack > 1 and 512 < width <= 1024:
        return 128, 128
    if pack > 1 and width >= 8192:
        return 512, 512
    return 256, 256


def _kernel(width, pack, indices, expression, zero):
    # Exact aligned tiles use packed global I/O. Other widths use scalar
    # loads with a predicated tail. Keep one row's transformed values in
    # registers across max and sum reductions, avoiding repeated bias reads.
    threads, group = _geometry(width, pack)
    items = (width + group * pack - 1) // (group * pack)
    args = ', '.join(f'const in{i}_type* p{i}' for i in range(len(indices)))
    pointers = ', '.join(f'in{i}_p' for i in range(len(indices)))
    dense = [i for i, index in enumerate(indices) if index == 'idx']
    packed_loads = '\n'.join(f'const auto a{i} = reinterpret_cast<const HipSoftmaxPack<in{i}_type, {pack}>*>(p{i})[start/{pack}];'
                             for i in dense)
    loads = '\n'.join(f'const float v{i} = float(a{i}.values[k]);' if i in dense and pack > 1
                      else f'const float v{i} = float(p{i}[{index}]);' for i, index in enumerate(indices))
    reduce_max = f'''
    maximum = __shfl(hip_softmax_group_max(maximum, {group}), 0, {group});
    ''' if group < threads else f'''
    const int wave = warpSize, lane = tid % wave;
    __shared__ float maxima[{threads // 32}], sums[{threads // 32}];
    maximum = hip_softmax_group_max(maximum, wave);
    if (lane == 0) maxima[tid/wave] = maximum;
    __syncthreads();
    maximum = maxima[0];
    #pragma unroll
    for (int g=1; g<{threads}/wave; ++g) maximum = fmaxf(maximum, maxima[g]);
    '''
    reduce_sum = f'''
    total = __shfl(hip_softmax_group_sum(total, {group}), 0, {group});
    ''' if group < threads else f'''
    total = hip_softmax_group_sum(total, wave);
    if (lane == 0) sums[tid/wave] = total;
    __syncthreads();
    total = sums[0];
    #pragma unroll
    for (int g=1; g<{threads}/wave; ++g) total += sums[g];
    '''
    store = f'''
    HipSoftmaxPack<out0_type, {pack}> result;
    #pragma unroll
    for (int k=0; k<{pack}; ++k) result.values[k] = out0_type(values[i][k]*inverse);
    reinterpret_cast<HipSoftmaxPack<out0_type, {pack}>*>(y)[start/{pack}] = result;
    ''' if pack > 1 else f'if (col < {width}) y[start] = out0_type(values[i][0]*inverse);'
    name = f'hip_softmax_bias_{pack}'
    kernel = f'''
__global__ __launch_bounds__({threads}) static void {name}({args}, out0_type* y, unsigned rows) {{
    constexpr int group = {group}, pack = {pack}, items = {items}, width = {width};
    const int tid = threadIdx.x % group;
    const unsigned row = blockIdx.x * ({threads}/group) + threadIdx.x/group;
    if (row >= rows) return;
    float values[items][pack], maximum = -INFINITY;
    #pragma unroll
    for (int i=0; i<items; ++i) {{
        const unsigned col = (tid + i*group)*pack;
        const unsigned start = row*width + col;
        {packed_loads if pack > 1 else ''}
        #pragma unroll
        for (int k=0; k<pack; ++k) {{
            float v = -INFINITY;
            if (col+k < width) {{
                const unsigned idx = start+k;
                {loads}
                v = {expression};
            }}
            values[i][k] = v;
            maximum = fmaxf(maximum, v);
        }}
    }}
    {reduce_max}
    maximum = hip_softmax_shift(maximum, {int(zero)});
    float total = 0.f;
    #pragma unroll
    for (int i=0; i<items; ++i) {{
        #pragma unroll
        for (int k=0; k<pack; ++k) {{
            values[i][k] = expf(values[i][k]-maximum);
            total += values[i][k];
        }}
    }}
    {reduce_sum}
    const float inverse = hip_softmax_inverse(total, {int(zero)});
    #pragma unroll
    for (int i=0; i<items; ++i) {{
        const unsigned col = (tid+i*group)*pack;
        const unsigned start = row*width+col;
        {store}
    }}
    return;
}}
'''
    launch = f'''
const unsigned rows = out0->num/{width};
if (rows) {{
    {name}<<<(rows+{threads//group}-1)/{threads//group},{threads}>>>({pointers},out0_p,rows);
    CHECK(hipGetLastError()==hipSuccess);
}}
'''
    return kernel, launch


def try_softmax_bias(x, zero_all_neg_inf=False):
    # Keep grad-bearing expressions and unsupported geometry on the ordinary
    # softmax path. The bounded plan is only worthwhile for substantial rows.
    if not jt.compiler.has_rocm or not jt.flags.no_grad or jt.flags.amp_reg:
        return None
    if not x.ndim or dtype_name(x.dtype) not in ('float32', 'float16', 'bfloat16'):
        return None
    width = int(x.shape[-1])
    if (x.is_finished or not x._storage_is_contiguous()
            or not 16 <= width <= 8192 or not (1 << 16) <= x.numel() <= 2147483647):
        return None
    from jittor._runtime.dispatch import dispatch_context
    if dispatch_context(x).backend != 'rocm':
        return None
    plan = _Plan(x)
    expression = plan.visit(x)
    if expression is None or not plan.operations or 'idx' not in plan.indices:
        return None
    if any(t.placement_backend not in (-1, x.placement_backend)
           or (t.placement_backend >= 0 and t.device_id != x.device_id)
           for t in plan.inputs):
        return None
    # Require at least one compact bias/scale operand; don't duplicate large
    # dense arithmetic with no opportunity for cache reuse.
    if not any(prod(shape) < plan.size for shape in plan.compact):
        return None
    inputs = plan.operands()
    pack = 4 if plan.dtype == 'float32' else 8
    # CodeOp copies noncontiguous operands to dense storage. Offsets on
    # otherwise contiguous inputs need a scalar path for alignment safety.
    _, group = _geometry(width, pack)
    if width <= 512 or width % (group * pack) or any(t._storage_offset() % pack for t in inputs):
        pack = 1
    from .softmax import _WIDE_HEADER
    return jt.code(x.shape, x.dtype, inputs, cuda_header=_WIDE_HEADER,
                   cuda_src=_source(width, pack, tuple(plan.indices), expression, bool(zero_all_neg_inf)),
                   backend='rocm')
