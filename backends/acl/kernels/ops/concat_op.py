from ._attributes import attribute_program, code_program
import jittor as jt


from collections import OrderedDict
from ._code import acl_code as concat_cmd, acl_emit, acl_program

_SPLIT_WITH_SIZE_PROGRAMS = OrderedDict()
_SPLIT_WITH_SIZE_CACHE_LIMIT = 256


def _get_split_with_size_program(split_sizes_tuple, dim: int):
    key = (split_sizes_tuple, dim)
    prog = _SPLIT_WITH_SIZE_PROGRAMS.get(key)
    if prog is not None:
        _SPLIT_WITH_SIZE_PROGRAMS.move_to_end(key)
        return prog
    prog = acl_program(
        "SplitWithSize",
        1,
        len(split_sizes_tuple),
        attributes={"splitSize": list(split_sizes_tuple), "dim": dim},
    )
    _SPLIT_WITH_SIZE_PROGRAMS[key] = prog
    if len(_SPLIT_WITH_SIZE_PROGRAMS) > _SPLIT_WITH_SIZE_CACHE_LIMIT:
        _SPLIT_WITH_SIZE_PROGRAMS.popitem(last=False)
    return prog

#: Training programs by their split sizes and axis. Inference uses the mapped
#: native op above this cache lookup and never builds a SplitWithSize gradient.
_CONCAT_PROGRAMS = {}
_CONCAT_PROGRAM_LIMIT = 4096
# CodeOp tracks multi-grad input liveness in a 64-bit uint64 mask (`in_mask >> i`).
_CONCAT_TRAINING_FAN_IN = 64


def _build_concat_program(split_sizes, dim):
    grad_attr_code = code_program(
        [
            '\n        op.jt_name = "splitwithsize";\n        ',
            attribute_program(
                "SplitWithSize", {"splitSize": list(split_sizes), "dim": dim}, variable="op"
            ),
            "\n        ",
        ]
    )
    grad_outputs = "\n".join(f"op.add(out{i}, false);" for i in range(len(split_sizes)))
    return acl_program(
        "Concat",
        len(split_sizes),
        1,
        attributes={"tensorNum": len(split_sizes), "dim": dim},
        multi_grad_src=code_program(
            [
                "\n            // aclop\n            SplitWithSizeOpRunner op;\n            op.add(dout, true);\n            ",
                grad_outputs,
                "\n            ",
                grad_attr_code,
                "\n            op.run();\n            ",
            ]
        ),
    )


def _validate_concat_inputs(input_tensors, dim):
    """Retain the provider's public errors outside the native success path."""
    if not input_tensors:
        raise ValueError("Concat expects at least one input tensor")
    first = input_tensors[0]
    ndim = first.ndim
    if not (-ndim <= dim < ndim):
        raise ValueError("dim out of range")
    if dim < 0:
        dim += ndim
    dt0 = first.dtype
    s0 = first.shape
    for i in range(1, len(input_tensors)):
        t = input_tensors[i]
        if t.ndim != ndim:
            if not (-t.ndim <= dim < t.ndim):
                raise ValueError("dim out of range")
            raise ValueError("All input tensors must have the same shape")
        if t.dtype != dt0:
            raise ValueError("All input tensors must have the same dtype")
        st = t.shape
        for ax in range(ndim):
            if ax != dim and st[ax] != s0[ax]:
                raise ValueError("All input tensors must have the same shape")
    return dim


class ConcatACL:
    def __call__(self, input_tensors, dim=0):
        if not isinstance(input_tensors, (list, tuple)):
            raise TypeError("Concat expects a list or tuple of tensors")
        if not isinstance(dim, int):
            raise TypeError("Concat dimension must be an integer")
        return self.execute(input_tensors, dim)

    def execute(self, input_tensors, dim=0):
        if jt.flags.no_grad:
            try:
                return jt.core.ops.mapped_concat(input_tensors, dim)
            except RuntimeError:
                # Native construction checks metadata once. Revisit Python
                # validation only to retain ValueError for malformed requests;
                # a backend/runtime error remains the original RuntimeError.
                _validate_concat_inputs(input_tensors, dim)
                raise
        dim = _validate_concat_inputs(input_tensors, dim)
        while len(input_tensors) > _CONCAT_TRAINING_FAN_IN:
            next_level = []
            for start in range(0, len(input_tensors), _CONCAT_TRAINING_FAN_IN):
                chunk = input_tensors[start:start + _CONCAT_TRAINING_FAN_IN]
                if len(chunk) == 1:
                    next_level.append(chunk[0])
                else:
                    next_level.append(self._training_concat(chunk, dim))
            input_tensors = next_level
        return self._training_concat(input_tensors, dim)

    def _training_concat(self, input_tensors, dim):
        self.input = input_tensors
        self.dim = dim
        split_sizes = tuple(int(tensor.shape[dim]) for tensor in input_tensors)
        key = (split_sizes, dim)
        program = _CONCAT_PROGRAMS.get(key)
        if program is None:
            program = _build_concat_program(split_sizes, dim)
            if len(_CONCAT_PROGRAMS) >= _CONCAT_PROGRAM_LIMIT:
                _CONCAT_PROGRAMS.clear()
            _CONCAT_PROGRAMS[key] = program
        return acl_emit(
            program,
            input_tensors,
            [input_tensors[0].dtype],
            [self.calculate_output_shape(input_tensors, dim)],
        )[0]

    def calculate_output_shape(self, input_tensors, axis):
        shape = list(input_tensors[0].shape)
        for tensor in input_tensors[1:]:
            shape[axis] += tensor.shape[axis]
        return tuple(shape)


class SplitWithSizeACL:
    def __call__(self, x, split_sizes, dim=0):
        return self.execute(x, split_sizes, dim)

    def execute(self, x, split_sizes, dim=0):
        output_shapes = []
        for size in split_sizes:
            shape = list(x.shape)
            shape[dim] = size
            output_shapes.append(shape)
        split_tuple = tuple(int(s) for s in split_sizes)
        dim_i = int(dim)
        prog = _get_split_with_size_program(split_tuple, dim_i)
        return tuple(
            acl_emit(
                prog,
                [x],
                [x.dtype] * len(split_tuple),
                output_shapes,
            )
        )
