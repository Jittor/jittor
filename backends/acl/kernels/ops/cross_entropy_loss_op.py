"""Per-sample cross entropy through CANN's own fused kernel.

Jittor's portable definition of :func:`jittor.nn.cross_entropy_loss` is around
nineteen elementwise nodes -- one-hot broadcast, row max, subtract, exp, two
reductions, multiply -- and eight of them walk the whole ``[N, C]`` logit
tensor. The ACL fused path issues one aclnn launch per node, so the loss cost
about thirty-five launches per step in all three benchmark models. This is the
same function in one launch forward and one backward.

The kernel is deliberately the ``reduction="none"`` form: the weighting and the
reduction stay in Python because jittor gives an out-of-range or ignored label
weight zero, whereas the CANN kernel gathers with the raw label and faults the
AI Core for anything outside ``[0, C)``.
"""

from ._code import acl_emit, acl_program

_ATTR_CODE = """
        op.jt_name = "cross_entropy_loss";
        """

_SANITIZED_ATTR_CODE = """
        op.jt_name = "cross_entropy_loss";
        auto _ign = data.find("ce_ignore_index");
        op.ignore_index = (_ign == data.end()) ? -1LL : static_cast<int64_t>(_ign->second);
        """

_GRAD_SRC = """
            // aclop
            CrossEntropyLossBackwardOpRunner op;
            op.add(dout, true);
            op.add(pout1, true);
            op.add(in1, true);
            op.add(out0, false);
            op.jt_name = "cross_entropy_loss_backward";
            op.run();
            """

_SANITIZED_GRAD_SRC = """
            // aclop
            CrossEntropyLossBackwardOpRunner op;
            op.add(dout, true);
            op.add(pout1, true);
            op.add(pout4, true);
            op.add(out0, false);
            op.jt_name = "cross_entropy_loss_backward";
            op.run();
            """

#: One shape-independent program; assembling it once keeps `acl_code` from
#: re-deriving the same cache key out of the same strings on every step.
_PROGRAM = None
_SANITIZED_PROGRAMS = {}


def _cross_entropy_program():
    global _PROGRAM
    if _PROGRAM is None:
        _PROGRAM = acl_program(
            "CrossEntropyLoss",
            2,
            4,
            attr_code=_ATTR_CODE,
            multi_grad_output=0,
            multi_grad_input_count=1,
            multi_grad_src=_GRAD_SRC,
        )
    return _PROGRAM


def _sanitized_cross_entropy_program(ignore_val):
    prog = _SANITIZED_PROGRAMS.get(ignore_val)
    if prog is None:
        extra = {"ce_ignore_index": float(ignore_val)} if ignore_val >= 0 else None
        prog = acl_program(
            "CrossEntropyLoss",
            2,
            7,
            attr_code=_SANITIZED_ATTR_CODE,
            extra_data=extra,
            multi_grad_output=0,
            multi_grad_input_count=1,
            multi_grad_src=_SANITIZED_GRAD_SRC,
        )
        if len(_SANITIZED_PROGRAMS) >= 256:
            _SANITIZED_PROGRAMS.clear()
        _SANITIZED_PROGRAMS[ignore_val] = prog
    return prog


class CrossEntropyLossACL:
    """Per-sample loss for 2-D float32 logits and int32/int64 labels."""

    def __call__(self, x, target):
        rows, classes = int(x.shape[0]), int(x.shape[1])
        # zlossOut and lseForZlossOut are rejected as null by the SDK even with
        # returnZloss=false, so they are allocated and dropped.
        return acl_emit(
            _cross_entropy_program(),
            [x, target],
            [x.dtype] * 4,
            [[rows], [rows, classes], [rows], [rows]],
        )[0]

    def sanitized(self, x, target, ignore_val=-1):
        """Fused target sanitization + per-sample cross entropy.

        Returns ``(raw_loss, target_weight, valid_count)`` where
        ``target_weight`` and ``valid_count`` are non-differentiable.
        """
        rows, classes = int(x.shape[0]), int(x.shape[1])
        if not target._storage_is_contiguous():
            target = target.contiguous()
        outs = acl_emit(
            _sanitized_cross_entropy_program(ignore_val),
            [x, target],
            [x.dtype, x.dtype, x.dtype, x.dtype, "int64", "float32", "float32"],
            [[rows], [rows, classes], [rows], [rows], [rows], [rows], [1]],
        )
        return outs[0], outs[5].stop_grad(), outs[6].stop_grad()
