"""Fixed last-axis largest/sorted Topk inference owner."""
from numbers import Integral

_TOPK_PROGRAM = None


class TopkACL:
    def __call__(self, input, k):
        global _TOPK_PROGRAM
        import jittor as jt
        from ._code import acl_emit, acl_program, canonical_dtype_name

        if not (jt.flags.no_grad or input.is_stop_grad()):
            raise RuntimeError("ACL Topk currently requires no_grad")
        if (input.ndim != 2 or any(int(size) <= 0 for size in input.shape)
                or not isinstance(k, Integral) or isinstance(k, bool)
                or not 0 < k <= input.shape[-1]):
            raise ValueError("ACL Topk requires nonempty rank-two input and positive legal k")
        if canonical_dtype_name(input.dtype) not in ("float16", "bfloat16", "float32"):
            raise TypeError("ACL Topk requires float16, bfloat16 or float32 input")
        if _TOPK_PROGRAM is None:
            _TOPK_PROGRAM = acl_program("Topk", 1, 2)
        shape = (input.shape[0], int(k))
        return tuple(acl_emit(_TOPK_PROGRAM, [input], [input.dtype, "int64"], [shape, shape]))
