import jittor as jt
from ._code import acl_code, acl_emit, acl_program


_INDEX_COPY_PROGRAMS = {}
_INDEX_SELECT_PROGRAMS = {}
_GATHER_INFER_PROGRAMS = {}
_SCATTER_INFER_PROGRAMS = {}

_INDEX_SELECT_GRAD_SRC = (
    "\n// aclop\n"
    "IndexSelectBackwardOpRunner op;\n"
    "op.add(dout, true);\n"
    "op.add(in1, true);\n"
    "op.add(out0, false);\n"
    "op.run();\n"
)


class IndexSelectACL:
    """Native aclnnIndexSelect with aclnnIndexAdd backward."""

    def __call__(self, input, dim, index, need_grad=None):
        dim = int(dim)
        if need_grad is None:
            need_grad = not bool(getattr(jt.flags, 'no_grad', 0))
        no_grad = not bool(need_grad)
        key = (dim, no_grad)
        program = _INDEX_SELECT_PROGRAMS.get(key)
        if program is None:
            if no_grad:
                program = acl_program("IndexSelect", 2, 1, attributes={"dim": dim})
            else:
                program = acl_program(
                    "IndexSelect",
                    2,
                    1,
                    attributes={"dim": dim},
                    extra_data={
                        "multi_grad_read_inputs_mask": 3,
                        "multi_grad_read_outputs_mask": 0,
                    },
                    multi_grad_input_count=1,
                    multi_grad_src=_INDEX_SELECT_GRAD_SRC,
                    multi_grad_attributes={"dim": dim},
                )
            _INDEX_SELECT_PROGRAMS[key] = program
        out_shape = list(input.shape)
        out_shape[dim] = int(index.shape[0])
        return acl_emit(program, [input, index], [input.dtype], [out_shape])[0]


class IndexCopyACL:
    """Out-of-place single-axis assignment for the no-grad setitem path."""

    def __call__(self, input, dim, index, source):
        dim = int(dim)
        program = _INDEX_COPY_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("IndexCopy", 3, 1, attributes={"dim": dim})
            _INDEX_COPY_PROGRAMS[dim] = program
        return acl_emit(
            program, [input, index, source], [input.dtype], [input.shape],
        )[0]


class GatherACL(jt.Function):
    @staticmethod
    def _fast_infer(input, dim, index):
        dim = int(dim)
        program = _GATHER_INFER_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("Gather", 2, 1, attributes={"dim": dim})
            _GATHER_INFER_PROGRAMS[dim] = program
        return acl_emit(program, [input, index], [input.dtype], [index.shape])[0]

    def execute(self, input, dim, index):
        self.dim = dim
        self.index = index
        self.input_shape = tuple(input.shape)
        return acl_code(
            "Gather", [input, index], output_dtypes=[input.dtype],
            output_shapes=[index.shape], attributes={"dim": dim},
        )[0]

    def grad(self, grad_output):
        tmp = jt.zeros(self.input_shape, dtype=grad_output.dtype)
        return acl_code(
            "Scatter", [tmp, self.index, grad_output], output_dtypes=[grad_output.dtype],
            output_shapes=[tmp.shape], attributes={"axis": self.dim, "reduction": 1},
        )[0]


class ScatterACL(jt.Function):
    @staticmethod
    def _fast_infer(input, dim, index, src, reduce="void"):
        dim = int(dim)
        red = 1 if reduce == "add" else 2 if reduce == "mul" else 0
        key = (dim, red)
        program = _SCATTER_INFER_PROGRAMS.get(key)
        if program is None:
            program = acl_program(
                "Scatter", 3, 1, attributes={"axis": dim, "reduction": red}
            )
            _SCATTER_INFER_PROGRAMS[key] = program
        return acl_emit(program, [input, index, src], [input.dtype], [input.shape])[0]

    def execute(self, input, dim, index, src, reduce="void"):
        self.dim = dim
        self.index = index
        self.reduce = reduce
        return acl_code(
            "Scatter", [input, index, src], output_dtypes=[input.dtype],
            output_shapes=[input.shape],
            attributes={"axis": dim, "reduction": 1 if reduce == "add" else 2 if reduce == "mul" else 0},
        )[0]

    def grad(self, grad_output):
        grad_input = acl_code(
            "Gather", [grad_output, self.index], output_dtypes=[grad_output.dtype],
            output_shapes=[self.index.shape], attributes={"dim": self.dim},
        )[0]
        return grad_output, None, None, grad_input


_INDEX_ADD_PROGRAMS = {}


class IndexAddACL(jt.Function):
    """Native aclnnIndexAdd (3-input IndexSelectBackwardOpRunner) with autograd."""

    @staticmethod
    def _emit(self_t, dim, index, source):
        dim = int(dim)
        program = _INDEX_ADD_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("IndexSelectBackward", 3, 1, attributes={"dim": dim})
            _INDEX_ADD_PROGRAMS[dim] = program
        return acl_emit(
            program, [self_t, index, source], [self_t.dtype], [self_t.shape]
        )[0]

    def execute(self, self_t, dim, index, source):
        self.dim = int(dim)
        self.index = index
        return self._emit(self_t, self.dim, index, source)

    def grad(self, grad_output):
        # d(self) = grad_output, d(dim)=None, d(index)=None, d(source) = index_select(grad_output, dim, index)
        grad_c = grad_output if grad_output._storage_is_contiguous() else grad_output.contiguous()
        grad_source = IndexSelectACL()(grad_c, self.dim, self.index, need_grad=False)
        return grad_output, None, None, grad_source
