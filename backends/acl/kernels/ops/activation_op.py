"""Native CANN aclnn activation kernels (forward + backward)."""

import jittor as jt
from ._attributes import attribute_program, code_program
from ._code import acl_emit, acl_program, cached_program, scalar_key

_PROGRAMS = {}




_MISH_GRAD_SRC = """
// aclop
MishBackwardOpRunner op;
op.add(dout, true);
op.add(in0, true);
op.add(out0, false);
op.jt_name = "mish_backward";
op.run();
"""

_LOGSIGMOID_GRAD_SRC = """
// aclop
LogSigmoidBackwardOpRunner op;
op.add(dout, true);
op.add(in0, true);
op.add(pout1, true);
op.add(out0, false);
op.jt_name = "logsigmoid_backward";
op.run();
"""

_SELU_GRAD_SRC = """
// aclop
SeluBackwardOpRunner op;
op.add(dout, true);
op.add(pout0, true);
op.add(out0, false);
op.jt_name = "selu_backward";
op.run();
"""

_HARDSWISH_GRAD_SRC = """
// aclop
HardswishBackwardOpRunner op;
op.add(dout, true);
op.add(in0, true);
op.add(out0, false);
op.jt_name = "hardswish_backward";
op.run();
"""

_HARDSIGMOID_GRAD_SRC = """
// aclop
HardsigmoidBackwardOpRunner op;
op.add(dout, true);
op.add(in0, true);
op.add(out0, false);
op.jt_name = "hardsigmoid_backward";
op.run();
"""


class MishACL:
    def __call__(self, x):
        prog = cached_program(_PROGRAMS, 
            "mish",
            lambda: acl_program("Mish", 1, 1, cuda_grad_src=[_MISH_GRAD_SRC]),
        )
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class LogSigmoidACL:
    def __call__(self, x):
        if getattr(jt.flags, "no_grad", 0) or x.is_stop_grad():
            prog = cached_program(_PROGRAMS, "logsigmoid_ng", lambda: acl_program("LogSigmoid", 1, 1))
            return acl_emit(prog, [x], [x.dtype], [x.shape])[0]
        prog = cached_program(_PROGRAMS, 
            "logsigmoid_tr",
            lambda: acl_program(
                "LogSigmoidForward",
                1,
                2,
                multi_grad_output=0,
                multi_grad_input_count=1,
                multi_grad_src=_LOGSIGMOID_GRAD_SRC,
            ),
        )
        return acl_emit(prog, [x], [x.dtype, x.dtype], [x.shape, x.shape])[0]


class SoftplusACL:
    def __call__(self, x, beta=1.0, threshold=20.0):
        b = float(beta)
        t = float(threshold)
        key = ("softplus", scalar_key(b), scalar_key(t))

        def _build():
            attrs = {"beta": b, "threshold": t}
            bwd = code_program([
                "\n// aclop\nSoftplusBackwardOpRunner op;\nop.add(dout, true);\nop.add(in0, true);\nop.add(out0, false);\n",
                attribute_program("SoftplusBackward", attrs),
                "\nop.run();\n",
            ])
            return acl_program("Softplus", 1, 1, attributes=attrs, cuda_grad_src=[bwd])

        return acl_emit(cached_program(_PROGRAMS, key, _build), [x], [x.dtype], [x.shape])[0]


class SeluACL:
    def __call__(self, x):
        prog = cached_program(_PROGRAMS, 
            "selu",
            lambda: acl_program(
                "Selu",
                1,
                1,
                multi_grad_output=0,
                multi_grad_input_count=1,
                multi_grad_src=_SELU_GRAD_SRC,
            ),
        )
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class EluACL:
    def __call__(self, x, alpha=1.0):
        a = float(alpha)
        key = ("elu", scalar_key(a))

        def _build():
            attrs = {"alpha": a, "scale": 1.0, "inputScale": 1.0, "isResult": False}
            bwd = code_program([
                "\n// aclop\nEluBackwardOpRunner op;\nop.add(dout, true);\nop.add(in0, true);\nop.add(out0, false);\n",
                attribute_program("EluBackward", attrs),
                "\nop.run();\n",
            ])
            return acl_program("Elu", 1, 1, attributes=attrs, cuda_grad_src=[bwd])

        return acl_emit(cached_program(_PROGRAMS, key, _build), [x], [x.dtype], [x.shape])[0]


class CeluACL:
    def __call__(self, x, alpha=1.0):
        a = float(alpha)
        key = ("celu", scalar_key(a))

        def _build():
            fwd_attrs = {"alpha": a}
            bwd_attrs = {"alpha": a, "scale": 1.0, "inputScale": 1.0 / a, "isResult": False}
            bwd = code_program([
                "\n// aclop\nEluBackwardOpRunner op;\nop.add(dout, true);\nop.add(in0, true);\nop.add(out0, false);\n",
                attribute_program("EluBackward", bwd_attrs),
                "\nop.run();\n",
            ])
            return acl_program("Celu", 1, 1, attributes=fwd_attrs, cuda_grad_src=[bwd])

        return acl_emit(cached_program(_PROGRAMS, key, _build), [x], [x.dtype], [x.shape])[0]


class HardswishACL:
    def __call__(self, x):
        prog = cached_program(_PROGRAMS, 
            "hardswish",
            lambda: acl_program("Hardswish", 1, 1, cuda_grad_src=[_HARDSWISH_GRAD_SRC]),
        )
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class HardsigmoidACL:
    def __call__(self, x):
        prog = cached_program(_PROGRAMS, 
            "hardsigmoid",
            lambda: acl_program("Hardsigmoid", 1, 1, cuda_grad_src=[_HARDSIGMOID_GRAD_SRC]),
        )
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class HardtanhACL:
    def __call__(self, x, min_val=-1.0, max_val=1.0):
        lo = float(min_val)
        hi = float(max_val)
        key = ("hardtanh", scalar_key(lo), scalar_key(hi))

        def _build():
            attrs = {"minVal": lo, "maxVal": hi}
            bwd = code_program([
                "\n// aclop\nHardtanhBackwardOpRunner op;\nop.add(dout, true);\nop.add(in0, true);\nop.add(out0, false);\n",
                attribute_program("HardtanhBackward", attrs),
                "\nop.run();\n",
            ])
            return acl_program("Hardtanh", 1, 1, attributes=attrs, cuda_grad_src=[bwd])

        return acl_emit(cached_program(_PROGRAMS, key, _build), [x], [x.dtype], [x.shape])[0]


class GluACL:
    def __call__(self, x, dim=-1):
        axis = int(dim)
        if axis < 0:
            axis += int(x.ndim)
        out_shape = list(x.shape)
        out_shape[axis] //= 2
        key = ("glu", axis)

        def _build():
            attrs = {"dim": axis}
            bwd = code_program([
                "\n// aclop\nGluBackwardOpRunner op;\nop.add(dout, true);\nop.add(in0, true);\nop.add(out0, false);\n",
                attribute_program("GluBackward", attrs),
                "\nop.run();\n",
            ])
            return acl_program("Glu", 1, 1, attributes=attrs, cuda_grad_src=[bwd])

        return acl_emit(cached_program(_PROGRAMS, key, _build), [x], [x.dtype], [out_shape])[0]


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
