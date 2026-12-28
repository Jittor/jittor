"""Shape arithmetic shared by frontends and device kernels."""


def broadcast_shape(*shapes):
    """Return the right-aligned broadcast shape, or None for a mismatch.

    The caller chooses whether an incompatible shape raises or declines a
    fast path. A singleton expands to zero when paired with an empty axis.
    """
    rank = max((len(shape) for shape in shapes), default=0)
    result = [1] * rank
    for shape in shapes:
        for axis, dim in enumerate(shape, rank - len(shape)):
            if result[axis] == 1:
                result[axis] = dim
            elif dim != 1 and dim != result[axis]:
                return None
    return tuple(result)
