import jittor as jt


from ._code import acl_code as stack_cmd
from ._code import acl_emit, acl_program

_STACK_PROGRAMS = {}
_STACK_PROGRAM_LIMIT = 256


def _validate_stack_inputs(input_tensors):
    if not input_tensors:
        raise ValueError("stack expects a non-empty list of tensors")
    first = input_tensors[0]
    dt0 = first.dtype
    s0 = tuple(first.shape)
    for t in input_tensors[1:]:
        if t.dtype != dt0:
            raise ValueError("All input tensors must have the same dtype")
        if tuple(t.shape) != s0:
            raise ValueError("All input tensors must have the same shape")


def stack_acl_fast(input_tensors, dim):
    """Zero-JIT ACL stack through the native mapped concat operator."""
    if not input_tensors:
        raise ValueError("stack expects a non-empty list of tensors")
    dim = int(dim)
    try:
        return jt.core.ops.mapped_concat([t.unsqueeze(dim) for t in input_tensors], dim)
    except RuntimeError:
        _validate_stack_inputs(input_tensors)
        raise


class StackACL(jt.Function):
    def __init__(self):
        super(StackACL, self).__init__()

    def execute(self, input_tensors, dim):
        if type(input_tensors) is tuple:
            input_tensors = list(input_tensors)
        if not isinstance(input_tensors, list):
            raise TypeError("Stack expects a list or tuple of tensors")
        self.input = input_tensors
        self.dim = dim
        try:
            return jt.core.ops.mapped_concat([t.unsqueeze(dim) for t in input_tensors], dim)
        except RuntimeError:
            _validate_stack_inputs(input_tensors)
            raise

    def grad(self, grad_output):
        grad_inputs = self.split_grad(grad_output, self.input, self.dim)
        return grad_inputs

    def split_grad(self, grad_output, input_tensors, axis):
        offset = []
        shapeVec = []
        dtypeVec = []
        for tensor in input_tensors:
            offset.append(tensor.shape[axis])
            dtypeVec.append(tensor.dtype)
            shapeVec.append(tensor.shape)

        result = stack_cmd(
            "SplitWithSize",
            [grad_output],
            output_dtypes=dtypeVec,
            output_shapes=shapeVec,
            attributes={"splitSize": list(offset), "dim": axis},
        )
        return result
