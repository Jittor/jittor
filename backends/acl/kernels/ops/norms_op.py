import jittor as jt
import numpy as np
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from ._attributes import code_program
from ._code import acl_emit, acl_program, scalar_key, structured_program
from ._code import acl_code as norms_cmd
from ._code import check_acl_float_dtype
from .._soc import soc_name


class BatchNormACL:
    def __init__(self, eps=1e-5, momentum=0.1, is_train=False):
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.is_train = bool(is_train)

    def __call__(self, x, weight, bias, running_mean, running_var):
        return jt.core.ops.mapped_batch_norm(
            [x, weight, bias, running_mean, running_var], self.is_train, self.momentum, self.eps)[0]


class LayerNormACL:
    def __init__(self, normalized_shape, eps: float = 1e-5, elementwise_affine: bool = True):
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine

    def __call__(self, x, weight, bias):
        input_value = check_acl_float_dtype(x, "layernorm")
        return jt.core.ops.mapped_layer_norm([input_value, weight, bias], self.normalized_shape, self.eps)[0]


class GroupNormACL:
    def __init__(self, num_groups, eps):
        self.num_groups = int(num_groups)
        self.eps = float(eps)

    def __call__(self, x, weight, bias):
        self.batch = int(x.shape[0])
        self.channels = int(x.shape[1])
        self.spatial_size = 1
        for size in x.shape[2:]:
            self.spatial_size *= int(size)
        program = _groupnorm_program(
            self.batch, self.channels, self.spatial_size, self.num_groups, self.eps
        )
        return acl_emit(
            program,
            [x, weight, bias],
            [x.dtype, x.dtype, x.dtype],
            [
                x.shape,
                (self.batch, self.num_groups),
                (self.batch, self.num_groups),
            ],
        )[0]


class RmsNormACL(jt.Function):
    def execute(self, x, weight, eps):
        self.input = x
        self.weight = weight
        reduced_shape = list(x.shape[:-1]) + [1]
        outputs = [
            jt.empty(x.shape, x.dtype),
            jt.empty(reduced_shape, "float32"),
        ]
        result = norms_cmd("RmsNorm", inputs=[x, weight], outputs=outputs,
                           attributes={"eps": eps})
        if not jt.flags.no_grad and soc_name().startswith("Ascend310P"):
            # This SoC can return correct y with a partly zero vendor rstd.
            # Preserve that output's lifetime, but obtain the backward's
            # statistics independently in FP32 on the device.
            self._vendor_rstd = result[1]
            with jt.no_grad(), jt.flag_scope(amp_reg=0):
                wide = x.float32()
                self.rstd = jt.rsqrt(
                    (wide * wide).mean(-1, keepdims=True) + float(np.float32(eps)))
        else:
            self.rstd = result[1]
        return result[0]

    def grad(self, grad_output):
        outputs = [
            jt.empty(self.input.shape, self.input.dtype),
            jt.empty(self.weight.shape, "float32"),
        ]
        result = norms_cmd(
            "RmsNormGrad",
            inputs=[grad_output, self.input, self.rstd, self.weight],
            outputs=outputs,
            attr_code='op.jt_name = "rmsnormgrad";',
        )
        grad_weight = result[1]
        if _jittor_dtype_name(self.weight.dtype) != "float32":
            grad_weight = grad_weight.cast(self.weight.dtype)
        return result[0], grad_weight


_GROUPED_NORM_HEADER = """
namespace jittor {}
#include "aclops/aclops.h"
"""


def _grouped_norm_program(kind, eps, sources, attribute_sets):
    """A grouped norm's program, assembled once per (kind, eps).

    Every layer of a model shares one eps, so this is one entry per kind for
    the life of the process; reassembling it -- the source fragments, the
    payload encoding and their keys -- had cost more than the node it built.
    """
    key = (kind, scalar_key(eps))
    program = _NORM_PROGRAMS.get(key)
    if program is None:
        program = structured_program(
            _GROUPED_NORM_HEADER, code_program(sources()), attribute_sets)
        _NORM_PROGRAMS[key] = program
    return program


class GroupedAddRmsNormACL:
    def __call__(self, x, residual, weight, eps):
        reduced_shape = list(x.shape[:-1]) + [1]
        outputs = [
            jt.empty(x.shape, x.dtype),
            jt.empty(x.shape, x.dtype),
            jt.empty(reduced_shape, "float32"),
        ]
        program = _grouped_norm_program(
            "GroupedAddRmsNorm", eps,
            lambda: [
                '\n// aclop\nBinaryOpRunner add_op;\nadd_op.name = "Add";\nadd_op.add(in0, true);\nadd_op.add(in1, true);\nadd_op.add(out1, false);\nadd_op.jt_name = "grouped_add_rms_norm";\nadd_op.run();\n\nRmsNormOpRunner norm_op;\nnorm_op.add(out1, true);\nnorm_op.add(in2, true);\nnorm_op.add(out0, false);\nnorm_op.add(out2, false);\nnorm_op.jt_name = "grouped_add_rms_norm";\n',
                'apply_acl_code_attributes(norm_op, data, "acl_payload.norm.", "RmsNorm");\n',
                "\nnorm_op.run();\n",
            ],
            {"norm": ("RmsNorm", {"eps": eps})},
        )
        result = acl_emit(program, [x, residual, weight], outputs=outputs)
        return result[0], result[1]


class GroupedBFloat16RmsNormACL:
    def __call__(self, x, unit_weight, weight, eps):
        reduced_shape = list(x.shape[:-1]) + [1]
        outputs = [
            jt.empty(x.shape, x.dtype),
            jt.empty(x.shape, x.dtype),
            jt.empty(reduced_shape, "float32"),
        ]
        program = _grouped_norm_program(
            "GroupedBFloat16RmsNorm", eps,
            lambda: [
                '\n// aclop\nRmsNormOpRunner norm_op;\nnorm_op.add(in0, true);\nnorm_op.add(in1, true);\nnorm_op.add(out1, false);\nnorm_op.add(out2, false);\nnorm_op.jt_name = "grouped_bfloat16_rms_norm";\n',
                'apply_acl_code_attributes(norm_op, data, "acl_payload.norm.", "RmsNorm");\n',
                '\nnorm_op.run();\n\nBinaryOpRunner multiply_op;\nmultiply_op.name = "Mul";\nmultiply_op.add(in2, true);\nmultiply_op.add(out1, true);\nmultiply_op.add(out0, false);\nmultiply_op.jt_name = "grouped_bfloat16_rms_norm";\nmultiply_op.run();\n',
            ],
            {"norm": ("RmsNorm", {"eps": eps})},
        )
        return acl_emit(program, [x, unit_weight, weight], outputs=outputs)[0]


class GroupedDualBFloat16RmsNormACL:
    def __call__(self, first, second, first_unit, second_unit, first_weight, second_weight, eps):
        first_rstd_shape = list(first.shape[:-1]) + [1]
        second_rstd_shape = list(second.shape[:-1]) + [1]
        outputs = [
            jt.empty(first.shape, first.dtype),
            jt.empty(second.shape, second.dtype),
            jt.empty(first.shape, first.dtype),
            jt.empty(second.shape, second.dtype),
            jt.empty(first_rstd_shape, "float32"),
            jt.empty(second_rstd_shape, "float32"),
        ]
        program = _grouped_norm_program(
            "GroupedDualBFloat16RmsNorm", eps,
            lambda: [
                '\n// aclop\nRmsNormOpRunner first_norm;\nfirst_norm.add(in0, true);\nfirst_norm.add(in2, true);\nfirst_norm.add(out2, false);\nfirst_norm.add(out4, false);\nfirst_norm.jt_name = "grouped_dual_bfloat16_rms_norm";\n',
                'apply_acl_code_attributes(first_norm, data, "acl_payload.first_norm.", "RmsNorm");\n',
                '\nfirst_norm.run();\n\nBinaryOpRunner first_multiply;\nfirst_multiply.name = "Mul";\nfirst_multiply.add(in4, true);\nfirst_multiply.add(out2, true);\nfirst_multiply.add(out0, false);\nfirst_multiply.jt_name = "grouped_dual_bfloat16_rms_norm";\nfirst_multiply.run();\n\nRmsNormOpRunner second_norm;\nsecond_norm.add(in1, true);\nsecond_norm.add(in3, true);\nsecond_norm.add(out3, false);\nsecond_norm.add(out5, false);\nsecond_norm.jt_name = "grouped_dual_bfloat16_rms_norm";\n',
                'apply_acl_code_attributes(second_norm, data, "acl_payload.second_norm.", "RmsNorm");\n',
                '\nsecond_norm.run();\n\nBinaryOpRunner second_multiply;\nsecond_multiply.name = "Mul";\nsecond_multiply.add(in5, true);\nsecond_multiply.add(out3, true);\nsecond_multiply.add(out1, false);\nsecond_multiply.jt_name = "grouped_dual_bfloat16_rms_norm";\nsecond_multiply.run();\n',
            ],
            {"first_norm": ("RmsNorm", {"eps": eps}), "second_norm": ("RmsNorm", {"eps": eps})},
        )
        result = acl_emit(
            program,
            [first, second, first_unit, second_unit, first_weight, second_weight],
            outputs=outputs,
        )
        return result[0], result[1]


_GROUPNORM_GRAD_SRC = "\n            // aclop\n            GroupNormBackwardOpRunner op;\n            op.add(dout, true);\n            op.add(in0, true);\n            op.add(pout1, true);\n            op.add(pout2, true);\n            op.add(in1, true);\n            op.add(out0, false);\n            op.add(out1, false);\n            op.add(out2, false);\n            \n            op.run();\n            "

#: A normalisation's whole program follows from its hyper-parameters, and a
#: layer keeps those for its lifetime: one entry serves every step.
_NORM_PROGRAMS = {}


def _groupnorm_program(batch, channels, spatial_size, groups, eps):
    key = ("GroupNorm", batch, channels, spatial_size, groups, scalar_key(eps))
    program = _NORM_PROGRAMS.get(key)
    if program is None:
        attributes = {
            "batch": batch,
            "channels": channels,
            "spatialSize": spatial_size,
            "groups": groups,
            "eps": eps,
        }
        program = acl_program(
            "GroupNorm",
            3,
            3,
            attributes=attributes,
            multi_grad_src=_GROUPNORM_GRAD_SRC,
            multi_grad_attributes=attributes,
        )
        _NORM_PROGRAMS[key] = program
    return program
