"""ACL dropout via ``aclnnDropout`` / ``aclnnDropoutBackward``.

The previous shape was a ``jt.Function`` that taped the input activation for
the backward even though the backward only reads the bit mask. That kept a
full float copy of every dropout's input for the life of the step -- the
cost ``_keep_scale`` in ``jittor.nn.functional.dropout`` exists to avoid.
A CodeOp with a secondary mask output (the LayerNorm pattern) keeps only
the mask, ``numel/8`` bytes, and needs no Python callable on the tape.
"""

import os
import sys

from .._soc import soc_name
from ._code import acl_emit, acl_program, check_acl_float_dtype, scalar_key
from ._attributes import code_program


_DROPOUT_PROGRAMS = {}
_DROPOUT_PROGRAM_LIMIT = 256
_ASCENDC_LIVE_RNG_DTYPE_NAMES = ("float32", "float16", "bfloat16")

_GRAD_SRC = code_program(
    [
        "\n            // aclop dsa_v2\n"
        "            DropoutBackwardOpRunner op;\n"
        "            op.add(dout, true);\n"
        "            op.add(pout1, true);\n"
        "            op.add(out0, false);\n"
        "            \n"
        "            op.run();\n"
        "            "
    ]
)


def _dtype_name(x):
    raw = str(x.dtype)
    dot = raw.rfind(".")
    return raw[dot + 1:] if dot >= 0 else raw


def ascendc_live_rng_supported(x, p, is_train):
    """Whether ``(x, p, is_train)`` can use AscendC live-RNG graph capture."""
    if not is_train:
        return False
    import numpy as np
    p_val = float(np.float32(float(p)))
    if not (0.0 < p_val < 1.0):
        return False
    if int(x.numel()) <= 0 or _dtype_name(x) not in _ASCENDC_LIVE_RNG_DTYPE_NAMES:
        return False
    if os.environ.get("ACL_DROPOUT_ASCENDC") == "0":
        return False
    soc = soc_name()
    if not soc or soc.startswith("Ascend310P"):
        return False
    return True


def _dropout_program(p, is_train, draw_slot=None):
    scale = (1.0 / (1.0 - p)) if (is_train and p > 0.0) else 1.0
    use_live_rng = draw_slot is not None
    key = (scalar_key(p), bool(is_train), scalar_key(scale), draw_slot)
    program = _DROPOUT_PROGRAMS.get(key)
    if program is None:
        # In legacy 1-input mode, seed/offset are required by the DropoutAttr
        # schema and ignored by the runner (`reserve_acl_random` draws from the
        # host counter, so `"uses_rng": 1` marks it non-recordable).
        # In 2-input live-RNG mode during StepCapture, input 1 is a live
        # device `int64[2]` `[seed, base]` buffer advanced before every replay
        # and `offset` carries the per-op `draw_slot`, so the device graph
        # generates independent masks on every replay.
        extra_data = {
            "multi_grad_read_inputs_mask": 0,
            "multi_grad_read_outputs_mask": 2,
        }
        if not use_live_rng:
            extra_data["uses_rng"] = 1
        program = acl_program(
            "Dropout",
            2 if use_live_rng else 1,
            2,
            attributes={
                "p": float(p),
                "train": bool(is_train),
                "seed": 0,
                "offset": int(draw_slot) if use_live_rng else 0,
            },
            attr_header="// dsa_v2\n",
            extra_data=extra_data,
            multi_grad_output=0,
            multi_grad_input_count=1,
            multi_grad_src=_GRAD_SRC,
            multi_grad_attributes={"scale": float(scale)},
        )
        if len(_DROPOUT_PROGRAMS) >= _DROPOUT_PROGRAM_LIMIT:
            _DROPOUT_PROGRAMS.clear()
        _DROPOUT_PROGRAMS[key] = program
    return program


class DropoutACL:
    """``aclnnDropout``; returns the scaled activation, keeps a bit mask."""

    def __call__(self, x, p=0.5, is_train=False, _live_rng_slot=None):
        input_value = check_acl_float_dtype(x, "dropout")
        p_val = float(p)
        train_flag = bool(is_train)
        num_elements = int(input_value.numel())
        # aclnnDropout's mask is bit-packed, padded to a multiple of 128
        # elements so the packing is 16-byte aligned.
        aligned_elements = (num_elements + 127) // 128 * 128
        mask_shape = (aligned_elements // 8,)

        inputs = [input_value]
        draw_slot = None
        if _live_rng_slot is not None:
            rng_state, draw_slot = _live_rng_slot
            inputs = [input_value, rng_state]
        else:
            step_capture = sys.modules.get("jittor._runtime.step_capture")
            if step_capture is not None and step_capture.active() and train_flag and p_val > 0.0:
                if ascendc_live_rng_supported(input_value, p_val, train_flag):
                    slot = step_capture.live_rng_slot()
                    if slot is not None:
                        rng_state, draw_slot = slot
                        inputs = [input_value, rng_state]
                if draw_slot is None:
                    from jittor._runtime.graph_replay import graph_replay_barrier
                    graph_replay_barrier("ACL dropout without AscendC live RNG")

        result = acl_emit(
            _dropout_program(p_val, train_flag, draw_slot=draw_slot),
            inputs,
            output_dtypes=[input_value.dtype, "uint8"],
            output_shapes=[input_value.shape, mask_shape],
        )
        return result[0]
