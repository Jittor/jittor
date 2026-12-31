import jittor as jt
from ._code import apply_adjoint, acl_code, canonical_dtype_name


class CumsumACL(jt.Function):
    def execute(self, input, dim=-1):
        if canonical_dtype_name(input.dtype) == "bool":
            raise NotImplementedError("CumsumACL is not implemented for Bool")
        if not -input.ndim <= dim < input.ndim:
            raise IndexError("cumsum dimension out of range")
        self.dim = dim
        return acl_code(
            "Cumsum", [input], output_dtypes=[input.dtype],
            output_shapes=[input.shape], attributes={"dim": self.dim},
        )[0]

    def grad(self, grad_output):
        if grad_output is None:
            return None
        from .flip_op import FlipACL

        flipped = apply_adjoint(FlipACL(), grad_output, [self.dim])
        cumulative = apply_adjoint(CumsumACL(), flipped, self.dim)
        return apply_adjoint(FlipACL(), cumulative, [self.dim])
