"""Batch proven pointwise Torch scan callbacks over adjacent prefixes."""
import dis
import functools
import inspect
import operator
import types


_ELEMENTWISE = frozenset(('+', '-', '*'))
_ORIGINAL_OPERATOR_ADD = operator.add
_OPERATORS = (_ORIGINAL_OPERATOR_ADD, operator.mul)
_ARITHMETIC_DESCRIPTORS = ('__add__', '__radd__', '__sub__', '__rsub__', '__mul__', '__rmul__')


def bind_tensor_arithmetic(context):
    tensor = context.target_namespace.Tensor
    descriptors = tuple(inspect.getattr_static(tensor, name) for name in _ARITHMETIC_DESCRIPTORS)
    context.state['scan_tensor_arithmetic'] = tensor, descriptors
    context.state['scan_torch_add'] = getattr(context.target_namespace, 'add', None)


def uses_bound_arithmetic(context):
    tensor, descriptors = context.state.get('scan_tensor_arithmetic', (None, ()))
    return tensor is context.target_namespace.Tensor and all(
        inspect.getattr_static(tensor, name, None) is original
        for name, original in zip(_ARITHMETIC_DESCRIPTORS, descriptors)
    )


@functools.lru_cache(maxsize=128)
def _pointwise_arithmetic(code, tree):
    # Recognize straight-line tensor arithmetic. The abstract stack tracks
    # tuples separately from tensor leaves so unpacking a tensor cannot observe
    # the batching dimension. Unknown opcodes leave the original fold in use.
    if (code.co_argcount != 2 or code.co_kwonlyargcount
            or code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)):
        return False
    local = {0: tree, 1: tree}
    stack = []
    for inst in dis.get_instructions(code):
        op, arg = inst.opname, inst.arg
        if op in ('RESUME', 'NOP'):
            continue
        if op in ('LOAD_FAST', 'LOAD_FAST_CHECK') and arg in local:
            stack.append(local[arg])
        elif op == 'STORE_FAST' and stack:
            local[arg] = stack.pop()
        elif op == 'UNPACK_SEQUENCE' and stack and isinstance(stack[-1], tuple) and len(stack[-1]) == arg:
            stack.extend(reversed(stack.pop()))
        elif op == 'BUILD_TUPLE' and 0 < arg <= len(stack):
            values = tuple(stack[-arg:])
            del stack[-arg:]
            stack.append(values)
        elif op == 'BINARY_OP' and inst.argrepr in _ELEMENTWISE and stack[-2:] == [0, 0]:
            stack.pop()
        elif op == 'RETURN_VALUE':
            return stack == [tree]
        else:
            return False
    return False


def _tuple_tree(value, tensor_type):
    if type(value) is tensor_type:
        return 0
    if type(value) is tuple and value:
        children = tuple(_tuple_tree(child, tensor_type) for child in value)
        return None if any(child is None for child in children) else children
    return None


def can_batch(combine_fn, xs, torch, leaves, context=None):
    representative = leaves[0]
    if any(x.shape != representative.shape or x.dtype != representative.dtype
           or x.device != representative.device for x in leaves):
        return False
    tree = _tuple_tree(xs, torch.Tensor)
    if tree is None:
        return False
    if tree == 0 and (any(combine_fn is op for op in _OPERATORS)
                      or (context is not None and is_binary_addition(combine_fn, context))):
        return True
    return isinstance(combine_fn, types.FunctionType) and _pointwise_arithmetic(combine_fn.__code__, tree)


def _compose_affine(left, right):
    left_scale, left_bias = left
    right_scale, right_bias = right
    return left_scale * right_scale, right_scale * left_bias + right_bias


@functools.lru_cache(maxsize=128)
def _instructions(code):
    return tuple((i.opname, i.arg) for i in dis.get_instructions(code)
                 if i.opname not in ('RESUME', 'NOP'))


def _add_lr(left, right):
    return left + right


def _add_rl(left, right):
    return right + left


_ADD_INSTRUCTIONS = frozenset((
    _instructions(_add_lr.__code__),
    _instructions(_add_rl.__code__),
))
_AFFINE_INSTRUCTIONS = _instructions(_compose_affine.__code__)


def is_binary_addition(combine_fn, context):
    if combine_fn is _ORIGINAL_OPERATOR_ADD:
        return True
    orig_torch_add = context.state.get('scan_torch_add')
    if (orig_torch_add is not None
            and combine_fn is orig_torch_add
            and getattr(context.target_namespace, 'add', None) is orig_torch_add):
        return True
    if type(combine_fn) is not types.FunctionType:
        return False
    code = combine_fn.__code__
    return (code.co_argcount == 2 and not code.co_kwonlyargcount
            and not code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
            and _instructions(code) in _ADD_INSTRUCTIONS)


def is_affine_composition(combine_fn):
    # Standalone arithmetic over the two pairs. Comparing local-slot operands
    # also proves which input participates in each operation and its order.
    if type(combine_fn) is not types.FunctionType:
        return False
    code = combine_fn.__code__
    return (code.co_argcount == 2 and not code.co_kwonlyargcount
            and not code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
            and _instructions(code) == _AFFINE_INSTRUCTIONS)


def batched_prefixes(values, combine, torch):
    length = values[0].shape[0]
    if length < 2:
        return values
    pair_count = length // 2
    pairs = combine([x[:2 * pair_count:2] for x in values], [x[1::2] for x in values])
    odd = batched_prefixes(pairs, combine, torch)
    if length > 2:
        tail = [x[2::2] for x in values]
        after_odd = combine([x[:(length - 1) // 2] for x in odd], tail)
        even = [torch.cat((x[:1], y), dim=0) for x, y in zip(values, after_odd)]
    else:
        even = [x[:1] for x in values]
    result = [torch.stack((x[:pair_count], y), dim=1).flatten(0, 1) for x, y in zip(even, odd)]
    if length % 2:
        result = [torch.cat((x, y[-1:]), dim=0) for x, y in zip(result, even)]
    return result
