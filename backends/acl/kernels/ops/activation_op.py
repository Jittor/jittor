"""Native CANN aclnn activation kernels (forward + backward)."""

import jittor as jt
from ._attributes import attribute_program, code_program
from ._code import acl_emit, acl_program, cached_program, scalar_key

_PROGRAMS = {}


def _act_bwd_src(runner_cls, jt_name, inputs=("dout", "in0")):
    adds = "\n".join(f"op.add({arg}, true);" for arg in inputs)
    return (
        f"\n// aclop\n{runner_cls} op;\n{adds}\nop.add(out0, false);\n"
        f'op.jt_name = "{jt_name}";\nop.run();\n'
    )


def _attr_act_program(fwd_op, bwd_op, fwd_attrs, bwd_attrs=None):
    bwd = code_program([
        f"\n// aclop\n{bwd_op}OpRunner op;\nop.add(dout, true);\nop.add(in0, true);\nop.add(out0, false);\n",
        attribute_program(bwd_op, fwd_attrs if bwd_attrs is None else bwd_attrs),
        "\nop.run();\n",
    ])
    return acl_program(fwd_op, 1, 1, attributes=fwd_attrs, cuda_grad_src=[bwd])


def _emit_simple_act(x, key, op_name, bwd_runner, bwd_jt_name):
    prog = cached_program(
        _PROGRAMS, key,
        lambda: acl_program(op_name, 1, 1, cuda_grad_src=[_act_bwd_src(bwd_runner, bwd_jt_name)]),
    )
    return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


def _emit_multi_act(x, key, op_name, bwd_runner, bwd_jt_name, inputs):
    prog = cached_program(
        _PROGRAMS, key,
        lambda: acl_program(
            op_name, 1, 1, multi_grad_output=0, multi_grad_input_count=1,
            multi_grad_src=_act_bwd_src(bwd_runner, bwd_jt_name, inputs),
        ),
    )
    return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class MishACL:
    def __call__(self, x):
        return _emit_simple_act(x, "mish", "Mish", "MishBackwardOpRunner", "mish_backward")


class SeluACL:
    def __call__(self, x):
        return _emit_multi_act(x, "selu", "Selu", "SeluBackwardOpRunner", "selu_backward", ("dout", "pout0"))


class HardswishACL:
    def __call__(self, x):
        return _emit_simple_act(x, "hardswish", "Hardswish", "HardswishBackwardOpRunner", "hardswish_backward")


class HardsigmoidACL:
    def __call__(self, x):
        return _emit_simple_act(x, "hardsigmoid", "Hardsigmoid", "HardsigmoidBackwardOpRunner", "hardsigmoid_backward")

_LOGSIGMOID_GRAD_SRC = _act_bwd_src(
    "LogSigmoidBackwardOpRunner", "logsigmoid_backward", ("dout", "in0", "pout1")
)


class LogSigmoidACL:
    def __call__(self, x):
        if getattr(jt.flags, "no_grad", 0) or x.is_stop_grad():
            prog = cached_program(_PROGRAMS, "logsigmoid_ng", lambda: acl_program("LogSigmoid", 1, 1))
            return acl_emit(prog, [x], [x.dtype], [x.shape])[0]
        prog = cached_program(
            _PROGRAMS,
            "logsigmoid_tr",
            lambda: acl_program(
                "LogSigmoidForward", 1, 2,
                multi_grad_output=0, multi_grad_input_count=1, multi_grad_src=_LOGSIGMOID_GRAD_SRC,
            ),
        )
        return acl_emit(prog, [x], [x.dtype, x.dtype], [x.shape, x.shape])[0]


class SoftplusACL:
    def __call__(self, x, beta=1.0, threshold=20.0):
        b, t = float(beta), float(threshold)
        prog = cached_program(
            _PROGRAMS,
            ("softplus", scalar_key(b), scalar_key(t)),
            lambda: _attr_act_program("Softplus", "SoftplusBackward", {"beta": b, "threshold": t}),
        )
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class EluACL:
    def __call__(self, x, alpha=1.0):
        a = float(alpha)
        attrs = {"alpha": a, "scale": 1.0, "inputScale": 1.0, "isResult": False}
        prog = cached_program(
            _PROGRAMS,
            ("elu", scalar_key(a)),
            lambda: _attr_act_program("Elu", "EluBackward", attrs),
        )
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class CeluACL:
    def __call__(self, x, alpha=1.0):
        a = float(alpha)
        prog = cached_program(
            _PROGRAMS,
            ("celu", scalar_key(a)),
            lambda: _attr_act_program(
                "Celu", "EluBackward", {"alpha": a},
                {"alpha": a, "scale": 1.0, "inputScale": 1.0 / a, "isResult": False},
            ),
        )
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class HardtanhACL:
    def __call__(self, x, min_val=-1.0, max_val=1.0):
        lo, hi = float(min_val), float(max_val)
        prog = cached_program(
            _PROGRAMS,
            ("hardtanh", scalar_key(lo), scalar_key(hi)),
            lambda: _attr_act_program("Hardtanh", "HardtanhBackward", {"minVal": lo, "maxVal": hi}),
        )
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class GluACL:
    def __call__(self, x, dim=-1):
        axis = int(dim)
        if axis < 0:
            axis += int(x.ndim)
        out_shape = list(x.shape)
        out_shape[axis] //= 2
        prog = cached_program(
            _PROGRAMS,
            ("glu", axis),
            lambda: _attr_act_program("Glu", "GluBackward", {"dim": axis}),
        )
        return acl_emit(prog, [x], [x.dtype], [out_shape])[0]


class PreluACL(jt.Function):
    def execute(self, x, weight):
        w_orig_shape = tuple(int(s) for s in weight.shape)
        w1d = weight.reshape((1,)) if weight.ndim == 0 else weight
        self.x = x
        self.w1d = w1d
        self.w_orig_shape = w_orig_shape
        prog = cached_program(_PROGRAMS, "prelu_fwd", lambda: acl_program("Prelu", 2, 1))
        return acl_emit(prog, [x, w1d], [x.dtype], [x.shape])[0]

    def grad(self, grad_out):
        prog = cached_program(_PROGRAMS, "prelu_bwd", lambda: acl_program("PreluBackward", 3, 2))
        dx, dw = acl_emit(
            prog,
            [grad_out, self.x, self.w1d],
            [self.x.dtype, self.w1d.dtype],
            [self.x.shape, self.w1d.shape],
        )
        if tuple(int(s) for s in dw.shape) != self.w_orig_shape:
            dw = dw.reshape(self.w_orig_shape)
        return dx, dw
