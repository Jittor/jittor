import jittor as jt
from ._code import check_acl_float_dtype


class SoftmaxACL(jt.Function):
    def execute(self, x, dim):
        check_acl_float_dtype(x, "softmax")
        return jt.core.ops.mapped_activation([x], "softmax", dim)

    __call__ = execute
