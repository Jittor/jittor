import jittor as jt
from ._code import apply_adjoint, acl_code


class FlipACL(jt.Function):
    def execute(self, input, dim):
        if type(dim) is tuple:
            dim = list(dim)
        if type(dim) is not list:
            dim = [dim]
        self.axes = list(dim)
        return acl_code(
            "Flip", [input], output_dtypes=[input.dtype],
            output_shapes=[input.shape], attributes={"axes": self.axes},
        )[0]

    def grad(self, grad_output):
        if grad_output is None:
            return None
        return apply_adjoint(FlipACL(), grad_output, self.axes)
