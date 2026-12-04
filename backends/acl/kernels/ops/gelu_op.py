"""Exact and tanh GELU through CANN's V2 kernels."""
import jittor as jt
from ._code import check_acl_float_dtype


class GeluACL:
    def execute(self, x, approximate="none"):
        check_acl_float_dtype(x, "gelu")
        if approximate not in ("none", "tanh"):
            raise ValueError("GELU approximation must be 'none' or 'tanh'")
        return jt.core.ops.mapped_activation([x], "gelu", int(approximate == "tanh"))

    __call__ = execute
