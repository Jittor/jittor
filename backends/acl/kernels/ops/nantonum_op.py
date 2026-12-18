from ._attributes import attribute_program, code_program
import jittor as jt


from ._code import acl_code as nantonum_cmd, acl_emit, acl_program, scalar_key
from .._soc import kernel_available


_NANTONUM_PROGRAMS = {}


def _nantonum_program(nan_val, posinf_val, neginf_val):
    key = (scalar_key(nan_val), scalar_key(posinf_val), scalar_key(neginf_val))
    prog = _NANTONUM_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "NanToNum",
            1,
            1,
            attributes={
                "nan": float(nan_val),
                "posinf": float(posinf_val),
                "neginf": float(neginf_val),
            },
        )
        _NANTONUM_PROGRAMS[key] = prog
    return prog


class _NanToNumGradFn(jt.Function):
    def execute(self, x, nan_val, posinf_val, neginf_val):
        self._x = x
        return acl_emit(
            _nantonum_program(nan_val, posinf_val, neginf_val),
            [x],
            output_dtypes=[x.dtype],
            output_shapes=[x.shape],
        )[0]

    def grad(self, grad_out):
        x = self._x
        finite = jt.isfinite(x)
        return jt.ternary(finite, grad_out, jt.zeros_like(grad_out))


def nan_to_num_acl(x, nan_val, posinf_val, neginf_val):
    """Single-kernel ACL ``aclnnNanToNum`` with exact autograd when grad is enabled."""
    if not kernel_available("NanToNum"):
        return None
    if getattr(jt.flags, "no_grad", 0) or x.is_stop_grad():
        return acl_emit(
            _nantonum_program(nan_val, posinf_val, neginf_val),
            [x],
            output_dtypes=[x.dtype],
            output_shapes=[x.shape],
        )[0]
    return _NanToNumGradFn.apply(x, nan_val, posinf_val, neginf_val)


class NanToNumACL(jt.Function):
    def __init__(self):
        super(NanToNumACL, self).__init__()

    def execute(self, input, nan_or_inf):
        if not kernel_available("NanToNum"):
            eq_pos = (input == float("inf")).reshape(-1)
            eq_neg = (input == float("-inf")).reshape(-1)
            not_pos = eq_pos.logical_not()
            not_neg = eq_neg.logical_not()
            out = input + 0.0
            flat = out.reshape(-1)
            flat[(eq_pos & eq_neg).nonzero().reshape(-1)] = nan_or_inf
            flat[(eq_pos & not_neg).nonzero().reshape(-1)] = -nan_or_inf
            flat[(eq_neg & not_pos).nonzero().reshape(-1)] = -nan_or_inf
            return out
        attr_code = code_program(
            [
                '\n        op.jt_name = "NanToNum";\n        ',
                attribute_program(
                    "NanToNum",
                    {"nan": nan_or_inf, "posinf": -nan_or_inf, "neginf": -nan_or_inf},
                    variable="op",
                ),
                "\n        ",
            ]
        )
        self.attr_code = attr_code
        result = nantonum_cmd(
            "NanToNum",
            [input],
            output_dtypes=[input.dtype],
            output_shapes=[input.shape],
            attr_code=self.attr_code,
        )[0]
        return result
