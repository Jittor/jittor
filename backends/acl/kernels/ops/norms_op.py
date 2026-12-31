import math
import os
from pathlib import Path
from ._code import acl_emit, acl_program, canonical_dtype_name, scalar_key, structured_program
from ._attributes import attribute_program, code_program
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
        # CodeOp may materialize strided operands before the runner sees
        # them. Check the original views here and the actual buffers there.
        inputs = [x, weight, bias, running_mean, running_var]
        inference_only = (not self.is_train and not self.return_stats
                          and canonical_dtype_name(x.dtype) == "float16" and jt.flags.no_grad
                          and all(t._storage_is_contiguous() for t in inputs))
        program = _batchnorm_program(self.is_train, self.momentum, self.eps, inference_only)
        outputs = acl_emit(
            program,
            inputs,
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


def _batchnorm_program(is_train, momentum, eps, inference_only=False):
    if inference_only:
        key = ("BatchNormInference", scalar_key(momentum), scalar_key(eps))
        program = _NORM_PROGRAMS.get(key)
        if program is None:
            attributes = {"is_train": False, "momentum": momentum, "eps": eps}
            program = acl_program("BatchNorm", 5, 3, attr_code=code_program([
                attribute_program("BatchNorm", attributes),
                "\nop.inference_only = true;",
            ]))
            _NORM_PROGRAMS[key] = program
        return program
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


_GEMMA_RMS_SRCS = {}
_ADD_GEMMA_RMS_SRCS = {}
_ASCENDC_NORM_DIR = Path(__file__).resolve().parent.parent / "ascendc"
_ADD_GEMMA_RMS_ASCENDC_PATH = str(_ASCENDC_NORM_DIR / "add_gemma_rmsnorm.cpp").replace("\\", "/")

_ADD_GEMMA_RMS_FUSED_HEADER = f"""
#include <cstdint>
#include <fstream>
#include <sstream>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "aclops/aclops.h"

namespace jittor {{
namespace {{

static string jt_norm_read_file(const char* path) {{
    std::ifstream ifs(path);
    if (!ifs.good()) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}}

using AddGemmaRmsBf16Fn = void (*)(
    void*, void*, void*, void*, void*, uint32_t, uint32_t, float, uint32_t, void*
);

static const string& jt_add_gemma_rmsnorm_src() {{
    static const string src = jt_norm_read_file(R"JTPATH({_ADD_GEMMA_RMS_ASCENDC_PATH})JTPATH");
    return src;
}}

static AddGemmaRmsBf16Fn jt_add_gemma_rmsnorm_bf16_fn() {{
    static auto fn = []() -> AddGemmaRmsBf16Fn {{
        const string& src = jt_add_gemma_rmsnorm_src();
        if (src.empty()) return nullptr;
        return reinterpret_cast<AddGemmaRmsBf16Fn>(
            acl_compile_ascendc_kernel(
                "acl_asc_add_gemma_rmsnorm_v1",
                src,
                "acl_add_gemma_rmsnorm_bf16_launch"
            )
        );
    }}();
    return fn;
}}

}}  // namespace
}}  // namespace jittor
"""

_ADD_GEMMA_RMS_FUSED_SRC = r"""
    float eps = static_cast<float>(this->data.at("eps"));
    bool strict = (this->data.at("strict") != 0.0);
    auto fn = jt_add_gemma_rmsnorm_bf16_fn();
    bool can_run_fused = (fn != nullptr)
        && ((reinterpret_cast<uintptr_t>(in0_p) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(in1_p) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(in2_p) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out0_p) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out1_p) & 31u) == 0u);
    if (strict) {
        CHECK(can_run_fused) << "Fused AddGemmaRmsNorm strict mode: launcher unavailable or unaligned pointer";
    }
    if (can_run_fused) {
        (void)out2_p;
        uint32_t D = static_cast<uint32_t>(in2->shape[0]);
        CHECK(D > 0u && D <= 8192u && (D & 15u) == 0u);
        uint64_t total_el = static_cast<uint64_t>(in0->num);
        CHECK(total_el % D == 0u);
        uint32_t num_rows = static_cast<uint32_t>(total_el / D);
        uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
        if (cores < 1u) cores = 1u;
        fn(in0_p, in1_p, in2_p, out0_p, out1_p, num_rows, D, eps, cores, acl_current_stream());
        acl_ascendc_maybe_sync();
    } else {
        GemmaRmsNormOpRunner op;
        op.eps = eps;
        op.add(in0, true);
        op.add(in1, true);
        op.add(in2, true);
        op.add(out0, false);
        op.add(out1, false);
        op.add(out2, false);
        op.jt_name = "acl_add_gemma_rms_norm_fallback";
        op.run();
    }
"""


def _can_use_fused_add_gemma_bf16(x, residual, weight):
    if os.environ.get("JT_ACL_FUSED_ADD_GEMMA_NORM", "1") == "0":
        return False
    if not getattr(jt.flags, "use_cuda", 0) or not jt.flags.no_grad:
        return False
    if not (isinstance(x, jt.Var) and isinstance(residual, jt.Var) and isinstance(weight, jt.Var)):
        return False
    if (canonical_dtype_name(x.dtype) != "bfloat16"
            or canonical_dtype_name(residual.dtype) != "bfloat16"
            or canonical_dtype_name(weight.dtype) != "bfloat16"):
        return False
    devs = {
        int(getattr(t, "device_id", -1))
        for t in (x, residual, weight)
        if getattr(t, "device_id", None) is not None and int(getattr(t, "device_id", -1)) >= 0
    }
    if len(devs) > 1:
        return False
    if tuple(x.shape) != tuple(residual.shape) or len(x.shape) < 1 or len(weight.shape) != 1:
        return False
    d = int(x.shape[-1])
    if d <= 0 or d > 8192 or (d & 15) != 0 or int(weight.shape[0]) != d:
        return False
    total = int(x.numel())
    if total <= 0 or (total // d) > 0x7FFFFFFF:
        return False
    return True


_FLT32_MAX = float(np.finfo(np.float32).max)


def gemma_rms_norm_acl(x, weight, eps=1e-6, residual=None):
    """Native CANN aclnnGemmaRmsNorm (and single-pass fused residual add+norm), ACLGraph-capturable."""
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0 or eps_f > _FLT32_MAX:
        raise ValueError(f"gemma_rms_norm_acl requires finite non-negative float32 eps, got {eps!r}")
    reduced_shape = list(x.shape[:-1]) + [1]
    if residual is None:
        src = _GEMMA_RMS_SRCS.get(eps_f)
        if src is None:
            src = (
                "\n// aclop\nGemmaRmsNormOpRunner op;\n"
                f"op.eps = {eps_f!r};\n"
                "op.add(in0, true);\nop.add(in1, true);\n"
                "op.add(out0, false);\nop.add(out1, false);\n"
                'op.jt_name = "acl_gemma_rms_norm";\nop.run();\n'
            )
            _GEMMA_RMS_SRCS[eps_f] = src
        return jt.code(
            [x.shape, reduced_shape],
            [x.dtype, "float32"],
            [x, weight],
            cuda_header='#include "aclops/aclops.h"\n',
            cuda_src=src,
            backend="acl",
        )[0]
    if _can_use_fused_add_gemma_bf16(x, residual, weight):
        x_c = x if x._storage_is_contiguous() else x.contiguous()
        r_c = residual if residual._storage_is_contiguous() else residual.contiguous()
        w_c = weight if weight._storage_is_contiguous() else weight.contiguous()
        strict_f = 1.0 if os.environ.get("JT_ACL_FUSED_ADD_GEMMA_NORM", "1") == "strict" else 0.0
        out0, out1, _ = jt.code(
            [x_c.shape, x_c.shape, reduced_shape],
            ["bfloat16", "bfloat16", "float32"],
            [x_c, r_c, w_c],
            cuda_header=_ADD_GEMMA_RMS_FUSED_HEADER,
            cuda_src=_ADD_GEMMA_RMS_FUSED_SRC,
            data={"eps": eps_f, "strict": strict_f},
            backend="acl",
        )
        return out0, out1
    src = _ADD_GEMMA_RMS_SRCS.get(eps_f)
    if src is None:
        src = (
            "\n// aclop\nGemmaRmsNormOpRunner op;\n"
            f"op.eps = {eps_f!r};\n"
            "op.add(in0, true);\nop.add(in1, true);\nop.add(in2, true);\n"
            "op.add(out0, false);\nop.add(out1, false);\nop.add(out2, false);\n"
            'op.jt_name = "acl_add_gemma_rms_norm";\nop.run();\n'
        )
        _ADD_GEMMA_RMS_SRCS[eps_f] = src
    out0, out1, _ = jt.code(
        [x.shape, x.shape, reduced_shape],
        [x.dtype, x.dtype, "float32"],
        [x, residual, weight],
        cuda_header='#include "aclops/aclops.h"\n',
        cuda_src=src,
        backend="acl",
    )
    return out0, out1


_ADD_RMS_FWD_SRCS = {}
_ADD_RMS_BWD_SRC = (
    "\n// aclop\n"
    "RmsNormGradOpRunner op;\n"
    "op.add(in0, true);\nop.add(in1, true);\nop.add(in2, true);\nop.add(in3, true);\n"
    "op.add(out0, false);\nop.add(out1, false);\n"
    'op.jt_name = "acl_add_rms_norm_grad";\nop.run();\n'
)
_ADD_RMS_BWD_DSUM_SRC = (
    "\n// aclop\n"
    "RmsNormGradOpRunner op;\n"
    "op.add(in0, true);\nop.add(in1, true);\nop.add(in2, true);\nop.add(in3, true);\nop.add(in4, true);\n"
    "op.add(out0, false);\nop.add(out1, false);\n"
    'op.jt_name = "acl_add_rms_norm_grad_dsum";\nop.run();\n'
)


class AddRmsNormTrainingACL(jt.Function):
    """Differentiable native CANN aclnnAddRmsNorm + aclnnRmsNormGrad."""

    def execute(self, x, residual, weight, eps):
        eps_f = float(eps)
        reduced_shape = list(x.shape[:-1]) + [1]
        src = _ADD_RMS_FWD_SRCS.get(eps_f)
        if src is None:
            src = (
                "\n// aclop\n"
                "RmsNormOpRunner op;\n"
                "auto *attr = new RmsNormAttr();\n"
                f"attr->eps = static_cast<float>({eps_f!r});\n"
                "op.op_attr.reset(attr);\n"
                "op.add(in0, true);\nop.add(in1, true);\nop.add(in2, true);\n"
                "op.add(out0, false);\nop.add(out1, false);\nop.add(out2, false);\n"
                'op.jt_name = "acl_add_rms_norm_train";\nop.run();\n'
            )
            _ADD_RMS_FWD_SRCS[eps_f] = src
        y, x_out, rstd = jt.code(
            [x.shape, x.shape, reduced_shape],
            [x.dtype, x.dtype, "float32"],
            [x, residual, weight],
            cuda_header='#include "aclops/aclops.h"\n',
            cuda_src=src,
            backend="acl",
        )
        self.x_out = x_out
        self.rstd = rstd
        self.weight = weight
        return y, x_out

    def grad(self, grad_y, grad_x_out):
        if grad_y is None:
            return grad_x_out, grad_x_out, None
        if grad_x_out is None:
            dx, dweight = jt.code(
                [self.x_out.shape, self.weight.shape],
                [self.x_out.dtype, self.weight.dtype],
                [grad_y, self.x_out, self.rstd, self.weight],
                cuda_header='#include "aclops/aclops.h"\n',
                cuda_src=_ADD_RMS_BWD_SRC,
                backend="acl",
            )
        else:
            dx, dweight = jt.code(
                [self.x_out.shape, self.weight.shape],
                [self.x_out.dtype, self.weight.dtype],
                [grad_y, self.x_out, self.rstd, self.weight, grad_x_out],
                cuda_header='#include "aclops/aclops.h"\n',
                cuda_src=_ADD_RMS_BWD_DSUM_SRC,
                backend="acl",
            )
        return dx, dx, dweight


_ADD_LN_FWD_SRCS = {}
_ADD_LN_BWD_NO_DSUM_SRC = (
    "\n// aclop\n"
    "AddLayerNormGradOpRunner op;\n"
    "op.add(in0, true);\nop.add(in1, true);\nop.add(in2, true);\n"
    "op.add(in3, true);\nop.add(in4, true);\nop.add(in5, true);\n"
    "op.add(out0, false);\nop.add(out1, false);\nop.add(out2, false);\n"
    'op.jt_name = "acl_add_layer_norm_grad";\nop.run();\n'
)
_ADD_LN_BWD_DSUM_SRC = (
    "\n// aclop\n"
    "AddLayerNormGradOpRunner op;\n"
    "op.add(in0, true);\nop.add(in1, true);\nop.add(in2, true);\n"
    "op.add(in3, true);\nop.add(in4, true);\nop.add(in5, true);\nop.add(in6, true);\n"
    "op.add(out0, false);\nop.add(out1, false);\nop.add(out2, false);\n"
    'op.jt_name = "acl_add_layer_norm_grad_dsum";\nop.run();\n'
)


def _add_layer_norm_fwd_code(x1, x2, weight, bias, eps_f):
    reduced_shape = list(x1.shape[:-1]) + [1]
    src = _ADD_LN_FWD_SRCS.get(eps_f)
    if src is None:
        src = (
            "\n// aclop\n"
            "AddLayerNormOpRunner op;\n"
            f"op.eps = {eps_f!r};\n"
            "op.additional_output = true;\n"
            "op.add(in0, true);\nop.add(in1, true);\nop.add(in2, true);\nop.add(in3, true);\n"
            "op.add(out0, false);\nop.add(out1, false);\nop.add(out2, false);\nop.add(out3, false);\n"
            'op.jt_name = "acl_add_layer_norm";\nop.run();\n'
        )
        _ADD_LN_FWD_SRCS[eps_f] = src
    return jt.code(
        [x1.shape, x1.shape, reduced_shape, reduced_shape],
        [x1.dtype, x1.dtype, "float32", "float32"],
        [x1, x2, weight, bias],
        cuda_header='#include "aclops/aclops.h"\n',
        cuda_src=src,
        backend="acl",
    )


class AddLayerNormACL(jt.Function):
    """Differentiable native CANN aclnnAddLayerNorm + aclnnAddLayerNormGrad."""

    @staticmethod
    def _fast_inference(x1, x2, weight, bias, eps):
        y, x_out, _, _ = _add_layer_norm_fwd_code(x1, x2, weight, bias, float(eps))
        return y, x_out

    def execute(self, x1, x2, weight, bias, eps):
        y, x_out, mean, rstd = _add_layer_norm_fwd_code(x1, x2, weight, bias, float(eps))
        self.x1 = x1
        self.x2 = x2
        self.rstd = rstd
        self.mean = mean
        self.weight = weight
        self.bias = bias
        return y, x_out

    def grad(self, grad_y, grad_x_out):
        if grad_y is None:
            return grad_x_out, grad_x_out, None, None
        if grad_x_out is None:
            dx, dw, db = jt.code(
                [self.x1.shape, self.weight.shape, self.bias.shape],
                [self.x1.dtype, self.weight.dtype, self.bias.dtype],
                [grad_y, self.x1, self.x2, self.rstd, self.mean, self.weight],
                cuda_header='#include "aclops/aclops.h"\n',
                cuda_src=_ADD_LN_BWD_NO_DSUM_SRC,
                backend="acl",
            )
        else:
            dx, dw, db = jt.code(
                [self.x1.shape, self.weight.shape, self.bias.shape],
                [self.x1.dtype, self.weight.dtype, self.bias.dtype],
                [grad_y, self.x1, self.x2, self.rstd, self.mean, self.weight, grad_x_out],
                cuda_header='#include "aclops/aclops.h"\n',
                cuda_src=_ADD_LN_BWD_DSUM_SRC,
                backend="acl",
            )
        return dx, dx, dw, db
