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

import jittor as jt


class CrossEntropyLossACL:
    """Per-sample loss for 2-D float32 logits and labels already in ``[0, C)``."""

    def __call__(self, x, target):
        return jt.core.ops.mapped_cross_entropy([x, target])[0]
