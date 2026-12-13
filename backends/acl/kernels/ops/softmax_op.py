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
        self.output = acl_code(
            "Softmax", [x], outputs=[jt.empty(x.shape, x.dtype)],
            attributes={"dim": dim},
        )[0]
        return self.output

    def grad(self, grad_output):
        return acl_code(
            "SoftmaxBackward", [grad_output, self.output],
            outputs=[jt.empty(grad_output.shape)],
            attributes={"dim": self.dim},
        )[0]
