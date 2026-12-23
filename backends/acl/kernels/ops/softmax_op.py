import jittor as jt
from ._attributes import attribute_program, code_program
from ._code import acl_code, acl_emit, acl_program, check_acl_float_dtype

_GRAD_PREFIX = """
// aclop
SoftmaxBackwardOpRunner op;
op.add(dout, true);
op.add(pout0, true);
op.add(out0, false);
"""

_SOFTMAX_PROGRAMS = {}
_ORIG_ACL_CODE = acl_code
_ORIG_ACL_EMIT = acl_emit
_ORIG_FUNCTION = getattr(jt, "Function", None)
_MAPPED_SOFTMAX = getattr(getattr(getattr(jt, "core", None), "ops", None), "mapped_softmax", None)


def _softmax_program(dim):
    dim = int(dim)
    program = _SOFTMAX_PROGRAMS.get(dim)
    if program is None:
        attributes = {"dim": dim}
        backward = code_program([
            _GRAD_PREFIX,
            attribute_program("SoftmaxBackward", attributes),
            "\nop.run();\n",
        ])
        program = acl_program(
            "Softmax", 1, 1, attributes=attributes, cuda_grad_src=[backward],
        )
        _SOFTMAX_PROGRAMS[dim] = program
    return program


def _softmax_fast_call(x, dim):
    check_acl_float_dtype(x, "softmax")
    if acl_emit is _ORIG_ACL_EMIT and _MAPPED_SOFTMAX is not None:
        return _MAPPED_SOFTMAX(x, int(dim))
    return acl_emit(_softmax_program(dim), [x], [x.dtype], [x.shape])[0]


class SoftmaxACL(jt.Function):
    @staticmethod
    def _try_fast(x, dim):
        if acl_code is _ORIG_ACL_CODE and getattr(jt, "Function", None) is _ORIG_FUNCTION:
            return _softmax_fast_call(x, dim)
        return None

    def __call__(self, x, dim):
        fast = self._try_fast(x, dim)
        if fast is not None:
            return fast
        return super().__call__(x, dim)

    def execute(self, x, dim):
        check_acl_float_dtype(x, "softmax")
        self.dim = dim
        self.input_dtype = x.dtype
        self.output = acl_code(
            "Softmax", [x], outputs=[jt.empty(x.shape, x.dtype)],
            attributes={"dim": dim},
        )[0]
        return self.output

    def grad(self, grad_output):
        # ACL requires matching dtypes for both inputs and the output. An
        # upstream mixed-precision/checkpoint branch may supply a half gradient
        # for a float32 softmax; preserve the saved forward precision.
        gradient = acl_code(
            "SoftmaxBackward", [grad_output.cast(self.output.dtype), self.output],
            outputs=[jt.empty(self.output.shape, self.output.dtype)],
            attributes={"dim": self.dim},
        )[0]
        return gradient.cast(self.input_dtype)


_LOG_SOFTMAX_GRAD_SRC = (
    "\n// aclop\n"
    "LogSoftmaxBackwardOpRunner op;\n"
    "op.add(dout, true);\n"
    "op.add(pout0, true);\n"
    "op.add(out0, false);\n"
    "op.run();\n"
)

_LOG_SOFTMAX_PROGRAMS = {}


def _log_softmax_program(dim, with_grad):
    key = (int(dim), bool(with_grad))
    program = _LOG_SOFTMAX_PROGRAMS.get(key)
    if program is None:
        attrs = {"dim": int(dim)}
        if with_grad:
            program = acl_program(
                "LogSoftmax",
                1,
                1,
                attributes=attrs,
                extra_data={
                    "multi_grad_read_inputs_mask": 0,
                    "multi_grad_read_outputs_mask": 1,
                },
                multi_grad_src=_LOG_SOFTMAX_GRAD_SRC,
                multi_grad_attributes=attrs,
            )
        else:
            program = acl_program("LogSoftmax", 1, 1, attributes=attrs)
        _LOG_SOFTMAX_PROGRAMS[key] = program
    return program


class LogSoftmaxACL:
    """Native aclnnLogSoftmax / aclnnLogSoftmaxBackward (no forward input retention)."""

    def __call__(self, x, dim):
        check_acl_float_dtype(x, "log_softmax")
        dim = int(dim)
        if dim < 0:
            dim += x.ndim
        with_grad = not bool(getattr(jt.flags, "no_grad", 0))
        return acl_emit(
            _log_softmax_program(dim, with_grad), [x], [x.dtype], [x.shape]
        )[0]
