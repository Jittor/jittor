"""Packed [N, ...] operations with nondecreasing int32/int64 offsets [S+1].

Offsets must start at zero and end at N. Each trailing feature is processed
independently. Reductions replace N by S and preserve the floating input dtype.
"""

from jittor_core import Var, ops

from .._core.dtypes import dtype_name
from .._runtime.dispatch import dispatch_context


def _segmented(values, offsets, mode):
    if not isinstance(values, Var) or not isinstance(offsets, Var):
        raise TypeError("values and offsets must be Jittor Vars")
    if not values.ndim:
        raise ValueError("values must have a leading token dimension")
    if offsets.ndim != 1 or not offsets.shape[0]:
        raise ValueError("offsets must have shape [num_segments + 1]")
    if dtype_name(offsets.dtype) not in ("int32", "int64"):
        raise TypeError("offsets must have dtype int32 or int64")
    if dispatch_context(values, offsets).backend not in ("cpu", "cuda", "acl"):
        raise ValueError("segmented operations require CPU, CUDA, or ACL tensors")
    return ops.segmented(values, offsets, mode)


def segmented_sum(values, offsets):
    """Sum packed rows in each segment, returning zero for empty segments."""
    return _segmented(values, offsets, 0)


def segmented_mean(values, offsets):
    """Average packed rows in each segment, returning zero for empty segments."""
    return _segmented(values, offsets, 1)


def segmented_max(values, offsets):
    """Maximum per segment, with -inf for empty segments and NaN propagation.

    Tied maxima (including multiple NaNs) share the gradient equally.
    """
    return _segmented(values, offsets, 2)


def segmented_min(values, offsets):
    """Minimum per segment, with +inf for empty segments and NaN propagation.

    Tied minima (including multiple NaNs) share the gradient equally.
    """
    return _segmented(values, offsets, 3)


def segmented_softmax(values, offsets):
    """Stable softmax over rows within each segment, preserving packed shape."""
    return _segmented(values, offsets, 4)
