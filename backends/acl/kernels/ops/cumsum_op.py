import jittor as jt
from ._code import acl_code


class CumsumACL(jt.Function):
    def execute(self, input, dim=-1):
        self.dim = dim
        return acl_code(
            "Cumsum", [input], output_dtypes=[input.dtype],
            output_shapes=[input.shape], attributes={"dim": dim},
        )[0]

    def grad(self, grad_output):
        if grad_output is None:
            return None
        from .flip_op import FlipACL

        flipped = FlipACL()(grad_output, [self.dim])
        cumulative = CumsumACL()(flipped, self.dim)
        return FlipACL()(cumulative, [self.dim])
