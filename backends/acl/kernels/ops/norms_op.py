from ._code import acl_emit, acl_program, canonical_dtype_name, scalar_key, structured_program
from ._attributes import code_program
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import jittor as jt
import numpy as np


from ._code import acl_code as norms_cmd
from ._code import check_acl_float_dtype
from .._soc import soc_name


class BatchNormACL:
    def __init__(self, eps=1e-5, momentum=0.1, is_train=False, return_stats=False):
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.is_train = bool(is_train)
        self.return_stats = bool(return_stats)

    def __call__(self, x, weight, bias, running_mean, running_var):
        channels = int(x.shape[1])
        stat_dtype = weight.dtype
        program = _batchnorm_program(self.is_train, self.momentum, self.eps)
        outputs = acl_emit(
            program,
            [x, weight, bias, running_mean, running_var],
            [x.dtype, stat_dtype, stat_dtype],
            [x.shape, (channels,), (channels,)],
        )
        if self.return_stats:
            return outputs[0], outputs[1], outputs[2]
        return outputs[0]


_ORIG_ACL_EMIT = acl_emit
_JT_CORE = getattr(jt, "core", None)
_JT_OPS = getattr(_JT_CORE, "ops", None)
_MAPPED_LAYER_NORM = getattr(_JT_OPS, "mapped_layer_norm", None)


class LayerNormACL:
    def __init__(self, normalized_shape, eps: float = 1e-5, elementwise_affine: bool = True):
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine

    @staticmethod
    def _fast_call(x, normalized_shape, weight, bias, eps):
        if type(normalized_shape) is int:
            norm_shape = (normalized_shape,)
        elif type(normalized_shape) is tuple:
            norm_shape = normalized_shape
        else:
            norm_shape = tuple(normalized_shape)
        input_value = check_acl_float_dtype(x, "layernorm")
        if acl_emit is _ORIG_ACL_EMIT and _MAPPED_LAYER_NORM is not None:
            return _MAPPED_LAYER_NORM(
                input_value, weight, bias, norm_shape, float(eps)
            )[0]
        nd = len(norm_shape)
        reduced_shape = list(input_value.shape[: len(input_value.shape) - nd]) + [1] * nd
        program = _layernorm_program(norm_shape, eps)
        return acl_emit(
            program,
            [input_value, weight, bias],
            [input_value.dtype] * 3,
            [input_value.shape, reduced_shape, reduced_shape],
        )[0]

    def __call__(self, x, weight, bias):
        return self._fast_call(x, self.normalized_shape, weight, bias, self.eps)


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
    @staticmethod
    def _fast_call(x, weight, eps):
        reduced_shape = list(x.shape[:-1]) + [1]
        program = _rmsnorm_program(eps)
        return acl_emit(
            program,
            [x, weight],
            [x.dtype, "float32"],
            [x.shape, reduced_shape],
        )[0]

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
            "GroupedAddRmsNormFused", eps,
            lambda: [
                '\n// aclop\nRmsNormOpRunner norm_op;\nnorm_op.add(in0, true);\nnorm_op.add(in1, true);\nnorm_op.add(in2, true);\nnorm_op.add(out0, false);\nnorm_op.add(out1, false);\nnorm_op.add(out2, false);\nnorm_op.jt_name = "grouped_add_rms_norm";\n',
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
            jt.empty(reduced_shape, "float32"),
        ]
        program = _grouped_norm_program(
            "GroupedBFloat16RmsNormDirect", eps,
            lambda: [
                '\n// aclop\nRmsNormOpRunner norm_op;\nnorm_op.add(in0, true);\nnorm_op.add(in1, true);\nnorm_op.add(out0, false);\nnorm_op.add(out1, false);\nnorm_op.jt_name = "grouped_bfloat16_rms_norm";\n',
                'apply_acl_code_attributes(norm_op, data, "acl_payload.norm.", "RmsNorm");\n',
                "\nnorm_op.run();\n",
            ],
            {"norm": ("RmsNorm", {"eps": eps})},
        )
        return acl_emit(program, [x, weight], outputs=outputs)[0]


class GroupedDualBFloat16RmsNormACL:
    def __call__(self, first, second, first_unit, second_unit, first_weight, second_weight, eps):
        first_rstd_shape = list(first.shape[:-1]) + [1]
        second_rstd_shape = list(second.shape[:-1]) + [1]
        outputs = [
            jt.empty(first.shape, first.dtype),
            jt.empty(second.shape, second.dtype),
            jt.empty(first_rstd_shape, "float32"),
            jt.empty(second_rstd_shape, "float32"),
        ]
        program = _grouped_norm_program(
            "GroupedDualBFloat16RmsNormDirect", eps,
            lambda: [
                '\n// aclop\nRmsNormOpRunner first_norm;\nfirst_norm.add(in0, true);\nfirst_norm.add(in2, true);\nfirst_norm.add(out0, false);\nfirst_norm.add(out2, false);\nfirst_norm.jt_name = "grouped_dual_bfloat16_rms_norm";\n',
                'apply_acl_code_attributes(first_norm, data, "acl_payload.first_norm.", "RmsNorm");\n',
                '\nfirst_norm.run();\n\nRmsNormOpRunner second_norm;\nsecond_norm.add(in1, true);\nsecond_norm.add(in3, true);\nsecond_norm.add(out1, false);\nsecond_norm.add(out3, false);\nsecond_norm.jt_name = "grouped_dual_bfloat16_rms_norm";\n',
                'apply_acl_code_attributes(second_norm, data, "acl_payload.second_norm.", "RmsNorm");\n',
                "\nsecond_norm.run();\n",
            ],
            {"first_norm": ("RmsNorm", {"eps": eps}), "second_norm": ("RmsNorm", {"eps": eps})},
        )
        result = acl_emit(
            program,
            [first, second, first_weight, second_weight],
            outputs=outputs,
        )
        return result[0], result[1]


_BATCHNORM_GRAD_SRC = "\n            // aclop\n            BatchNormBackwardOpRunner op;\n            op.add(dout, true);\n            op.add(in0, true);\n            op.add(in1, true);\n            op.add(in3, true);\n            op.add(in4, true);\n            op.add(pout1, true);\n            op.add(pout2, true);\n            op.add(out0, false);\n            op.add(out1, false);\n            op.add(out2, false);\n            \n            op.run();\n            "

_LAYERNORM_GRAD_SRC = "\n            // aclop\n            LayerNormBackwardOpRunner op;\n            op.add(dout, true);\n            op.add(in0, true);\n            op.add(pout1, true);\n            op.add(pout2, true);\n            op.add(in1, true);\n            op.add(in2, true);\n            op.add(out0, false);\n            op.add(out1, false);\n            op.add(out2, false);\n            \n            op.run();\n            "

_GROUPNORM_GRAD_SRC = "\n            // aclop\n            GroupNormBackwardOpRunner op;\n            op.add(dout, true);\n            op.add(in0, true);\n            op.add(pout1, true);\n            op.add(pout2, true);\n            op.add(in1, true);\n            op.add(out0, false);\n            op.add(out1, false);\n            op.add(out2, false);\n            \n            op.run();\n            "

_RMSNORM_GRAD_SRC = (
    "\n            // aclop\n"
    "            RmsNormGradOpRunner op;\n"
    "            op.add(dout, true);\n"
    "            op.add(in0, true);\n"
    "            op.add(pout1, true);\n"
    "            op.add(in1, true);\n"
    "            op.add(out0, false);\n"
    "            op.add(out1, false);\n"
    "            op.jt_name = \"rmsnormgrad\";\n"
    "            op.run();\n"
    "            "
)

#: A normalisation's whole program follows from its hyper-parameters, and a
#: layer keeps those for its lifetime: one entry serves every step.
_NORM_PROGRAMS = {}


def _batchnorm_program(is_train, momentum, eps):
    key = ("BatchNorm", bool(is_train), scalar_key(momentum), scalar_key(eps))
    program = _NORM_PROGRAMS.get(key)
    if program is None:
        attributes = {"is_train": bool(is_train), "momentum": momentum, "eps": eps}
        program = acl_program(
            "BatchNorm",
            5,
            3,
            attributes=attributes,
            extra_data={"multi_grad_read_outputs_mask": 6},
            multi_grad_input_count=3,
            multi_grad_src=_BATCHNORM_GRAD_SRC,
            multi_grad_attributes=attributes,
        )
        _NORM_PROGRAMS[key] = program
    return program


def _layernorm_program(normalized_shape, eps):
    key = ("LayerNorm", tuple(normalized_shape), scalar_key(eps))
    program = _NORM_PROGRAMS.get(key)
    if program is None:
        attributes = {"eps": eps, "normalizedShape": list(normalized_shape)}
        program = acl_program(
            "LayerNorm",
            3,
            3,
            attributes=attributes,
            # ACL requires gradOut to match the forward input. Checkpoint
            # replay can supply a BF16 gradient to an FP32 normalization.
            extra_data={"multi_grad_match_output_dtype": 1},
            multi_grad_src=_LAYERNORM_GRAD_SRC,
            multi_grad_attributes=attributes,
        )
        _NORM_PROGRAMS[key] = program
    return program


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


def _rmsnorm_program(eps):
    eps_f = float(eps)
    key = ("RmsNorm", scalar_key(eps_f))
    program = _NORM_PROGRAMS.get(key)
    if program is None:
        program = acl_program(
            "RmsNorm",
            2,
            2,
            attributes={"eps": eps_f},
            extra_data={
                "multi_grad_read_inputs_mask": 3,
                "multi_grad_read_outputs_mask": 2,
            },
            multi_grad_src=_RMSNORM_GRAD_SRC,
        )
        _NORM_PROGRAMS[key] = program
    return program
