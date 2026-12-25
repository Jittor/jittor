from ._code import acl_emit, acl_program, code_with_attributes
from ._attributes import attribute_program, code_program, runner_for_alias
import jittor as jt


from ._code import acl_code as rope_cmd
from .._soc import kernel_available, soc_name

_ROPE_GRAD_SRC = (
    "\n            // aclop\n"
    "            RotaryPositionEmbeddingGradOpRunner op;\n"
    "            op.add(dout, true);\n"
    "            op.add(in1, true);\n"
    "            op.add(in2, true);\n"
    "            op.add(in0, true);\n"
    "            op.add(out0, false);\n"
    "            op.add(out1, false);\n"
    "            op.add(out2, false);\n"
    "            op.jt_name = \"rotary_position_embedding_grad\";\n"
    "            op.run();\n"
    "            "
)

_ROPE_PROGRAMS = {}


def _rope_program(with_grad):
    key = bool(with_grad)
    program = _ROPE_PROGRAMS.get(key)
    if program is None:
        kwargs = {"attr_code": 'op.jt_name = "rotary_position_embedding";'}
        if with_grad:
            kwargs["multi_grad_src"] = _ROPE_GRAD_SRC
            kwargs["extra_data"] = {
                "multi_grad_read_inputs_mask": 7,
                "multi_grad_read_outputs_mask": 0,
            }
        program = acl_program("RotaryPositionEmbedding", 3, 1, **kwargs)
        _ROPE_PROGRAMS[key] = program
    return program


class ExpandRotaryCacheACL:
    def __call__(self, cache):
        width = int(cache.shape[-1])
        half = width // 2
        full_shape = list(cache.shape)
        half_shape = list(full_shape)
        half_shape[-1] = half
        outputs = [
            jt.empty(full_shape, cache.dtype),
            jt.empty(full_shape, cache.dtype),
            jt.empty(half_shape, cache.dtype),
            jt.empty(half_shape, cache.dtype),
        ]
        result = code_with_attributes(
            backend="acl",
            outputs=outputs,
            inputs=[cache],
            cuda_header="""
namespace jittor {}
#include "aclops/aclops.h"
""",
            cuda_src=code_program(
                [
                    '\n// aclop\nSplitWithSizeOpRunner split_op;\nsplit_op.add(in0, true);\nsplit_op.add(out2, false);\nsplit_op.add(out3, false);\nsplit_op.jt_name = "expand_rotary_cache";\n',
                    attribute_program(
                        "SplitWithSize",
                        {"splitSize": [half, half], "dim": cache.ndim - 1},
                        variable="split_op",
                    ),
                    '\nsplit_op.run();\n\nConcatOpRunner cos_op;\ncos_op.add(out2, true);\ncos_op.add(out2, true);\ncos_op.add(out0, false);\ncos_op.jt_name = "expand_rotary_cache";\n',
                    attribute_program(
                        "Concat", {"tensorNum": 2, "dim": cache.ndim - 1}, variable="cos_op"
                    ),
                    '\ncos_op.run();\n\nConcatOpRunner sin_op;\nsin_op.add(out3, true);\nsin_op.add(out3, true);\nsin_op.add(out1, false);\nsin_op.jt_name = "expand_rotary_cache";\n',
                    attribute_program(
                        "Concat", {"tensorNum": 2, "dim": cache.ndim - 1}, variable="sin_op"
                    ),
                    "\nsin_op.run();\n",
                ]
            ),
        )
        return result[0], result[1]


_GROUPED_QK_ROPE_PROGRAMS = {}


class GroupedQKRmsNormRotaryACL:
    def __call__(self, query, key, query_unit, key_unit, query_weight, key_weight, cos, sin, eps):
        query_rstd_shape = list(query.shape[:-1]) + [1]
        key_rstd_shape = list(key.shape[:-1]) + [1]
        outputs = [
            jt.empty(query.shape, query.dtype),
            jt.empty(key.shape, key.dtype),
            jt.empty(query_rstd_shape, "float32"),
            jt.empty(key_rstd_shape, "float32"),
        ]
        key_eps = float(eps)
        program = _GROUPED_QK_ROPE_PROGRAMS.get(key_eps)
        if program is None:
            from ._code import structured_program
            header = """
namespace jittor {}
#include "aclops/aclops.h"
#include "aclops/acl_code_attributes.h"
"""
            program = structured_program(
                header,
                code_program([
                    '\n// aclop\nRmsNormOpRunner query_norm;\nquery_norm.add(in0, true);\nquery_norm.add(in2, true);\nquery_norm.add(out0, false);\nquery_norm.add(out2, false);\nquery_norm.jt_name = "grouped_qk_rms_norm_rotary";\n',
                    'apply_acl_code_attributes(query_norm, data, "acl_payload.query_norm.", "RmsNorm");\n',
                    '\nquery_norm.run();\n\nRmsNormOpRunner key_norm;\nkey_norm.add(in1, true);\nkey_norm.add(in3, true);\nkey_norm.add(out1, false);\nkey_norm.add(out3, false);\nkey_norm.jt_name = "grouped_qk_rms_norm_rotary";\n',
                    'apply_acl_code_attributes(key_norm, data, "acl_payload.key_norm.", "RmsNorm");\n',
                    '\nkey_norm.run();\n\nRotaryPositionEmbeddingOpRunner qk_rope;\nqk_rope.add(out0, true);\nqk_rope.add(out1, true);\nqk_rope.add(in4, true);\nqk_rope.add(in5, true);\nqk_rope.add(out0, false);\nqk_rope.add(out1, false);\nqk_rope.jt_name = "grouped_qk_rms_norm_rotary";\nqk_rope.run();\n',
                ]),
                {"query_norm": ("RmsNorm", {"eps": key_eps}), "key_norm": ("RmsNorm", {"eps": key_eps})},
            )
            _GROUPED_QK_ROPE_PROGRAMS[key_eps] = program
        result = acl_emit(
            program,
            [query, key, query_weight, key_weight, cos, sin],
            outputs=outputs,
        )
        return result[0], result[1]


class RotaryPositionEmbeddingACL(jt.Function):
    @staticmethod
    def _fast_call(x, cos, sin):
        with_grad = not getattr(jt.flags, "no_grad", 0)
        return acl_emit(_rope_program(with_grad), [x, cos, sin], [x.dtype], [x.shape])[0]

    def execute(self, x, cos, sin):
        self.input = x
        self.cos = cos
        self.sin = sin
        self._composite = int(x.shape[-2]) == 1 and soc_name().startswith("Ascend310P")
        if self._composite:
            # The CANN rope kernel corrupts degenerate seq_len=1 tiles on
            # Ascend310P (NaN/garbage for wide head counts). The elementwise
            # form is the same math and stays correct everywhere.
            half = int(x.shape[-1]) // 2
            rot_x = jt.concat(
                [-x[..., half:], x[..., :half]], dim=-1)
            return x * cos + rot_x * sin
        output = jt.empty(x.shape, x.dtype)
        return rope_cmd(
            "RotaryPositionEmbedding",
            [x, cos, sin],
            outputs=[output],
            attr_code='op.jt_name = "rotary_position_embedding";',
        )[0]

    def grad(self, grad_output):
        if self._composite or not kernel_available(
                "RotaryPositionEmbeddingGrad"):
            return self._grad_composite(grad_output)
        outputs = [
            jt.empty(self.input.shape, self.input.dtype),
            jt.empty(self.cos.shape, self.cos.dtype),
            jt.empty(self.sin.shape, self.sin.dtype),
        ]
        result = rope_cmd(
            "RotaryPositionEmbeddingGrad",
            [grad_output, self.cos, self.sin, self.input],
            outputs=outputs,
            attr_code='op.jt_name = "rotary_position_embedding_grad";',
        )
        return result[0], result[1], result[2]

    def _grad_composite(self, grad_output):
        """Mode-0 (half) rotary backward from elementwise ops, for SoCs whose
        CANN opp has the forward kernel but no grad kernel (Ascend310P).

        Forward is out = x*cos + R(x)*sin with R([x1,x2]) = [-x2, x1] on the
        half split. R is orthogonal with R^T = -R, so
        dx = dy*cos + R^T(dy*sin) = dy*cos + [dy2*sin2, -dy1*sin1]."""
        x, cos, sin = self.input, self.cos, self.sin
        half = int(x.shape[-1]) // 2
        dy_sin = grad_output * sin
        dx = grad_output * cos + jt.concat(
            [dy_sin[..., half:], -dy_sin[..., :half]], dim=-1
        )
        rot_x = jt.concat([-x[..., half:], x[..., :half]], dim=-1)
        dcos = _reduce_to_shape(grad_output * x, cos.shape)
        dsin = _reduce_to_shape(grad_output * rot_x, sin.shape)
        return dx, dcos, dsin


def _reduce_to_shape(value, target_shape):
    """Sum ``value`` over the axes a broadcast ``target_shape`` collapses."""
    axes = [
        axis
        for axis, (actual, target) in enumerate(zip(value.shape, target_shape))
        if target == 1 and actual != 1
    ]
    if axes:
        value = value.sum(tuple(axes), keepdims=True)
    return value.reshape(target_shape)
